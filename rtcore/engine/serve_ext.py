from pathlib import Path
from datetime import datetime,timezone
import json
import os
import sys
import time
from zoneinfo import ZoneInfo
import torch


class ServeWorkerExt:
    def rt_begin_base_readout(self):

        if getattr(self, '_rt_base_sample', None) is not None:
            raise RuntimeError('Native Ouro readout is already active')
        runner = self.model_runner
        model = self.get_model()
        original = runner.sample
        leader = getattr(self, 'rank', 0) == 0
        self._rt_base_sample = original
        self._rt_base_rows = []

        def sample(hidden_states, input_batch, grammar_output):
            prompt_lengths = runner.req_states.prompt_len.gpu[input_batch.idx_mapping]
            positions = input_batch.positions[input_batch.logits_indices]
            output_indices = positions - prompt_lengths + 1
            captured = []
            model._rt_prefill_mask = output_indices <= 0
            model._depth_callback = captured.append if leader else None
            try:
                result = original(hidden_states, input_batch, grammar_output)
            finally:
                model._rt_prefill_mask = None
                model._depth_callback = None
            if leader:
                diagnostics, = captured
                self._rt_base_rows.append((tuple(input_batch.req_ids), output_indices,
                                             diagnostics, result[1].detach().clone()))
            return result

        runner.sample = sample
        return True

    def rt_end_base_readout(self):
        self.model_runner.sample = self._rt_base_sample
        self._rt_base_sample = None
        rows, self._rt_base_rows = self._rt_base_rows, []
        traces = {}
        if rows:
            diagnostics = torch.cat([values for _, _, values, _ in rows]).float().cpu().tolist()
            positions = torch.cat([indices for _, indices, _, _ in rows]).cpu().tolist()
            sampled = torch.cat([counts for _, _, _, counts in rows]).cpu().tolist()
            offset = 0
            for requests, _, _, _ in rows:
                for index, request in enumerate(requests, offset):

                    if sampled[index] and positions[index] >= 0:
                        traces.setdefault(request, {})[positions[index]] = diagnostics[index]
                offset += len(requests)
        return traces

    def rt_begin_ref_trace(self, output):

        model=self.get_model()
        if not model.model.teacher_trace:
            raise ValueError('Teacher RPC requires the all-loop readout engine')


        if getattr(self, 'rank', 0) != 0:
            return False
        if getattr(self,'_rt_ref_orig',None) is not None:
            raise RuntimeError('Teacher trace is already active')
        self._rt_ref_out=Path(output);self._rt_ref_out.mkdir(parents=True,exist_ok=True)
        self._rt_ref_chunks={}
        runner=self.model_runner
        original=runner._get_prompt_logprobs_dict
        self._rt_ref_orig=original
        def capture(hidden_states,num_scheduled_tokens):

            payload=hidden_states.detach().to('cpu')
            for req_id in runner.input_batch.req_ids:
                count=num_scheduled_tokens[req_id]
                index=runner.input_batch.req_id_to_index[req_id]
                offset=int(runner.query_start_loc.np[index])
                start=int(runner.requests[req_id].num_computed_tokens)
                self._rt_ref_chunks.setdefault(req_id,[]).append((start,payload[offset:offset+count]))
            return original(hidden_states,num_scheduled_tokens)
        runner._get_prompt_logprobs_dict=capture
        return True

    def rt_end_ref_trace(self):
        if getattr(self, 'rank', 0) != 0:
            return {}
        from safetensors.torch import save_file
        original=getattr(self,'_rt_ref_orig',None)
        if original is None:raise RuntimeError('No teacher trace is active')
        self.model_runner._get_prompt_logprobs_dict=original
        self._rt_ref_orig=None
        model=self.get_model();loops=model.model.total_ut_steps;hidden=model.config.hidden_size
        result={}
        try:
            for index,(req_id,chunks) in enumerate(self._rt_ref_chunks.items()):
                length=max(start+len(chunk) for start,chunk in chunks)
                packed=chunks[0][1].new_empty((length,loops*hidden+loops))
                covered=torch.zeros(length,dtype=torch.bool)
                executed=0
                for start,chunk in chunks:
                    packed[start:start+len(chunk)]=chunk;covered[start:start+len(chunk)]=True
                    executed+=len(chunk)*loops
                if not covered.all():raise RuntimeError('Teacher trace has missing prefill positions')
                states=packed[:,:loops*hidden].reshape(length,loops,hidden).permute(1,0,2).contiguous()
                gates=packed[:,loops*hidden:].T.unsqueeze(-1).contiguous()
                path=self._rt_ref_out/f'request_{index:06d}.safetensors'
                save_file(dict(states=states,gates=gates),str(path))
                result[req_id]=dict(path=str(path),input_positions=length,executed_token_loops=executed)
        finally:self._rt_ref_chunks={}
        return result

    def rt_start_trace(self):
        model=self.get_model()
        self._rt_depth_rows=[]
        self._rt_trace_counts={}
        self._rt_prog_clock=time.monotonic()
        def capture(depths):
            request_ids=list(self.model_runner.input_batch.req_ids)
            if len(request_ids)!=depths.shape[0]:
                raise RuntimeError('Depth diagnostics require one logits row per request; no speculative decoding or prompt logprobs')


            discarded=set(self.model_runner.discard_request_indices.np[
                :self.model_runner.num_discarded_requests].tolist())
            self._rt_depth_rows.append((request_ids,depths.detach().clone(),discarded))
            for index,request_id in enumerate(request_ids):
                if index in discarded:continue
                self._rt_trace_counts[request_id]=self._rt_trace_counts.get(request_id,0)+1
            now=time.monotonic()
            if now-self._rt_prog_clock>=10:
                print(json.dumps(dict(event='vllm_generation_progress',
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    local_time=datetime.now(timezone.utc).astimezone(ZoneInfo(os.environ.get('RT_LOG_TZ','Asia/Shanghai'))).isoformat(),
                    generated_tokens=self._rt_trace_counts)),file=sys.stderr,flush=True)
                self._rt_prog_clock=now
        model._depth_callback=capture
        return True

    def rt_finish_trace(self):
        self.get_model()._depth_callback=None
        rows=getattr(self,'_rt_depth_rows',[])
        result={}
        if rows:
            flat=torch.cat([values for _,values,_ in rows]).float().cpu().tolist()
            offset=0
            for request_ids,values,discarded in rows:
                for index,request_id in enumerate(request_ids):
                    if index in discarded:continue
                    result.setdefault(request_id,dict(depths=[],gate_logits=[]))
                    result[request_id]['depths'].append(int(flat[offset+index][0]))
                    result[request_id]['gate_logits'].append(flat[offset+index][1:])
                offset+=len(request_ids)
        self._rt_depth_rows=[]
        return result

    def rt_load_weights(self, filename, version):

        from safetensors import safe_open
        if int(version)<=getattr(self,'_rt_w_ver',-1):
            raise ValueError('Inference weight versions must increase monotonically')
        with safe_open(str(Path(filename)),framework='pt',device='cpu') as source:
            names=list(source.keys())
            loaded=self.get_model().load_weights((name,source.get_tensor(name)) for name in names)
        self._rt_w_ver=int(version)
        return dict(weight_version=int(version),source_tensors=len(names),loaded_parameters=len(loaded))

    def rt_health(self):
        return dict(weight_version=getattr(self,'_rt_w_ver',0),
                    model_type=type(self.get_model()).__name__,
                    configured_recurrent_steps=int(self.get_model().model.total_ut_steps))
