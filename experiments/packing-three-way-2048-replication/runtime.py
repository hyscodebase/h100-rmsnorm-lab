"""Three-way GPU runtime, loaded only after source and host-lock admission.

H100 results are not claimed until the registered pilot and timing records are
produced. Importing this module itself does not import a framework.
"""
import hashlib
import json
from pathlib import Path

import adapters
import protocol
import runtime_support as support

ROWS=(512,2048)
RESET_CUBIN={512:'322c7f17ff327c1a455ab2dbbb2fdbd1fac6dcbcfb53c3c141fe6f16946cb078',
             2048:'952f66b8c4627750e50d29c347ab49728e1e34f9398a101551891493f402375b'}
sha=lambda raw:hashlib.sha256(raw).hexdigest()


class NumericalMismatch(RuntimeError):pass


def validation_order(target):
    if target not in protocol.BACKENDS:raise ValueError('Unknown measured implementation')
    return [name for name in protocol.BACKENDS if name!=target]+[target]


def _validated_bursts(mode,seed,pool,timing_bursts):
    """Keep the seed-9700 calibration pilot separate from held-out units."""
    if mode=='pilot':
        if seed!=9700 or pool is not None:raise ValueError('Fresh pilot9700 with no pool required')
        return None
    if mode=='timing':
        if seed not in range(9701,9719) or pool not in protocol.POOLS:
            raise ValueError('Unregistered timing unit')
        if type(timing_bursts) is not int or timing_bursts<=0:
            raise RuntimeError('Positive pilot-frozen timing work is missing')
        return timing_bursts
    raise ValueError('Unknown runtime stage')


def post_measure_guard(check_measured,validate_all):
    """Observe measured output before any validation replay can overwrite it."""
    observation=check_measured()
    if any(observation[key] for key in ('normalized_mismatches','residual_mismatches','tail_mismatches','guard_mismatches')):
        raise NumericalMismatch('Measured output or preserved boundary differs before any validation mutation')
    return observation,validate_all()


def _sources(q,torch,state):
    return {name:q.tensor_sha(torch,state[name]) for name in ('src_x','src_r','weight')}


def _pointers(state):
    tensors={**state['pools'],**{n:state[n] for n in ('src_x','src_r','weight')}}
    spans=[];out={}
    for name,t in tensors.items():
        address=int(t.data_ptr());size=int(t.numel())*int(t.element_size())
        if address%16 or any(address<right and left<address+size for left,right in spans):
            raise RuntimeError('Source/reference/treatment base allocations overlap or are unaligned')
        spans.append((address,address+size))
        out[name]=dict(address=address,bytes=size,shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),device=str(t.device))
    return out


def _unchanged(q,torch,state):
    if _pointers(state)!=state['pointers'] or _sources(q,torch,state)!=state['source_hashes']:
        raise RuntimeError('Immutable source/weight or storage pointers changed')


def _record_codegen(compiled,label,artifacts,expected=None,rows=None):
    if expected is not None:adapters.validate_compiled_codegen(compiled,label)
    else:
        if any(type(v) is not int for v in (compiled.metadata.num_warps,compiled.n_regs,compiled.n_spills)):
            raise RuntimeError('Reset resource metadata must use exact integers')
        if (compiled.metadata.num_warps,compiled.n_regs,compiled.n_spills)!=(8,18,0):
            raise RuntimeError('Original reset resources changed')
    metadata,payloads=support._codegen(compiled)
    if expected is not None:
        actual=dict(num_warps=metadata['num_warps'],n_regs=metadata.get('n_regs'),n_spills=metadata.get('n_spills'),
            artifact_sha256={k:metadata['artifact_sha256'][k] for k in ('ptx','cubin')})
        if actual!=expected:raise RuntimeError('Original PTX/cubin/resources changed: '+label)
    elif metadata['artifact_sha256']['cubin']!=RESET_CUBIN[rows]:
        raise RuntimeError('Original prefix/full reset cubin changed')
    for kind,raw in payloads.items():
        name=f'{label}-{metadata["artifact_sha256"]["cubin"]}-{sha(raw)}.{kind}'
        if name in artifacts and artifacts[name]!=raw:raise RuntimeError('Artifact name reused with different bytes')
        artifacts[name]=raw
    return metadata


def _reference(torch,operator,state,stream):
    # Sources are identical in every active slot, so one full2048 reference
    # slot serves all comparisons. The whole reference pair remains allocated.
    with torch.cuda.stream(stream):
        state['reference'][0].copy_(state['src_x']);state['reference'][1].copy_(state['src_r'])
        if operator(*state['reference'],state['weight'],1e-6) is not None:
            raise RuntimeError('Qualified in-place reference returned a value')
    stream.synchronize()


def _compare_common(torch,q,state,pool,active_rows):
    _unchanged(q,torch,state)
    torch.cuda.reset_peak_memory_stats();baseline=int(torch.cuda.memory_allocated())
    counts={'normalized_mismatches':0,'residual_mismatches':0,'tail_mismatches':0,
            'guard_mismatches':0};differences=[]
    for slot in range(pool):
        x,r=state['full_views'][slot]
        q.buffer_contract(torch,(x,r,state['weight']),2048,4096)
        for name,observed,reference in (('normalized_mismatches',x,state['reference'][0]),
                ('residual_mismatches',r,state['reference'][1])):
            count,first=support._compare_tensor(torch,observed[:active_rows],reference[:active_rows]);counts[name]+=count
            if first is not None:differences.append(dict(slot=slot,output=name,first=first,count=count))
        if active_rows < 2048:
            for observed,reference in zip((x,r),state['reference']):
                count,_=support._compare_tensor(torch,observed[active_rows:],reference[active_rows:]);counts['tail_mismatches']+=count
    for guard in state['guard_views']:
        counts['guard_mismatches'] += int(torch.count_nonzero(guard.view(torch.int16) != 0x3f80).item())
    temporary=max(0,int(torch.cuda.max_memory_allocated())-baseline)
    if temporary>support.TEMP_LIMIT:raise RuntimeError('Comparison temporary allocation exceeds64MiB')
    _unchanged(q,torch,state)
    return dict(**counts,first_differences=differences,slots_checked=pool,full_rows_compared=2048,
        active_rows_compared=active_rows,tail_rows_compared=2048-active_rows,
        guard_rows_per_output_checked=1,guard_output_buffers_checked=len(state['guard_views']),
        # Guard rows exist for all 1,152 allocated slots, including those
        # beyond the active timed pool; report the number actually scanned.
        guard_slots_checked=len(state['guard_views'][0]),
        guard_pattern_bf16_bits='3f80',comparison_temporary_peak_bytes=temporary,
        source_hashes_stable=True,pointers_stable=True)


def _validate_all(torch,q,operator,state,graphs,pool,stream,target):
    _reference(torch,operator,state,stream);results={}
    for name in validation_order(target):
        with torch.cuda.stream(stream):graphs[name,2048,pool].replay()
        stream.synchronize();full=_compare_common(torch,q,state,pool,2048)
        with torch.cuda.stream(stream):graphs[name,512,pool].replay()
        stream.synchronize();prefix=_compare_common(torch,q,state,pool,512)
        if any(d[k] for d in (full,prefix) for k in ('normalized_mismatches','residual_mismatches','tail_mismatches','guard_mismatches')):
            raise NumericalMismatch('Full/prefix output or preserved tail differs: '+name)
        results[name]=dict(full=full,prefix=prefix,active_prefix_reset_verified=True)
    return dict(backend_checks=results,validation_order=validation_order(target),target_warmed_last=True,
        active_pool_outputs_bit_exact=True,reference_outputs_bit_exact=True,source_hashes=state['source_hashes'],
        source_hashes_stable=True,source_pointers_stable=True)


def _capture(torch,q,reset,bound,state,pool,name,rows,stream,record,artifacts,checkpoint,codegen,inspector):
    graph=torch.cuda.CUDAGraph(keep_graph=True);compiled={};calls=[]
    with torch.cuda.graph(graph,stream=stream):
        for index in range(1152):
            slot=index%pool;x,r=state['row_views'][rows][slot]
            q.buffer_contract(torch,(x,r,state['weight']),rows,4096)
            calls.append(dict(pair=index,slot=slot,input=x.data_ptr(),residual=r.data_ptr(),weight=state['weight'].data_ptr()))
            kernel=reset.reset_pair(x.view(torch.int16),r.view(torch.int16),state['src_x'][:rows].view(torch.int16),state['src_r'][:rows].view(torch.int16))
            compiled[id(kernel)]=(f'reset_m{rows}',kernel,None,rows)
            returned=bound[name].invoke(x,r,state['weight'])
            if name!='qualified_cpp':compiled[id(returned)]=(name,returned,codegen[name],None)
    key=f'{name}-m{rows}-p{pool}';geometry=inspector.graph_metadata(int(graph.raw_cuda_graph()))
    record.setdefault('graphs',{})[key]=geometry
    record.setdefault('capture_bindings',{})[key]=dict(calls=calls,
        scope='Actual capture-time tensor dispatch pointers plus source/schema and replay/output checks; CUDA graph API verifies topology, not opaque kernel argument pointers')
    for label,kernel,expected,size in compiled.values():
        metadata=_record_codegen(kernel,label,artifacts,expected,size)
        previous=record.setdefault('compiled_codegen',{}).get(label)
        if previous is not None and previous!=metadata:raise RuntimeError('Codegen changed across captures')
        record['compiled_codegen'][label]=metadata
    graph.instantiate()
    with torch.cuda.stream(stream):graph.replay()
    stream.synchronize();checkpoint();return graph


def run_prepared(plan,prepared,args,record,compiled_artifacts,checkpoint):
    if not isinstance(plan,dict) or plan.get('registered') is not True:
        raise RuntimeError('Unregistered three-way runtime is blocked before imports or effects')
    import preparation
    public=preparation.require_prepared(prepared,plan)
    import gpu_lock
    gpu_lock.assert_supervised_worker();gpu_lock.assert_retained_for_runtime()
    # Missing bridge fields refuse before any framework import.
    codegen=prepared.qualified_codegen;source_hashes=prepared.expected_source_hashes;manifest=prepared.manifest
    if set(codegen)!=set(adapters.EXPECTED_CODEGEN):raise RuntimeError('Both original qualified codegen identities required')
    bursts=_validated_bursts(args.mode,args.seed,args.pool,prepared.timing_bursts)
    helpers = preparation.load_qualification_helpers(prepared, plan)
    q = helpers["two_physical"]
    import torch
    import triton
    import reset_views
    import graph_metadata
    import pair_loader
    reset=reset_views.load_prepared(require_capability=lambda:preparation.require_prepared(prepared,plan),
        assert_supervised_worker=gpu_lock.assert_supervised_worker,assert_retained_lock=gpu_lock.assert_retained_for_runtime)
    record.update(public_proof=dict(public),runtime_stage='framework_imports_after_capability_and_retained_lock',
        environment=q.environment(torch,triton,q.k.load_plan(),manifest),timed_backends=list(protocol.BACKENDS))
    maps=q.native_library_maps();q.verify_runtime_driver(maps,manifest);record['runtime_library_maps']={'before_extension':maps}
    operator,schema=q.load_baseline(torch,Path(args.extension));record['loaded_schema']=schema
    four,two,retained=pair_loader.load_pair(Path(__file__).resolve().parents[2],
        require_capability=lambda:preparation.require_prepared(prepared,plan),assert_supervised_worker=gpu_lock.assert_supervised_worker,
        assert_retained_lock=gpu_lock.assert_retained_for_runtime,expected_source_hashes=source_hashes,sha=sha,two_helper=q)
    bound=adapters.bind_all(operator,four,two)
    maps=q.native_library_maps();q.verify_runtime_driver(maps,manifest);record['runtime_library_maps']['after_extension']=maps
    record['resources']={'before_allocation':support._memory(torch)};checkpoint()
    if record['resources']['before_allocation']['free_bytes']<plan['workload']['persistent_output_bytes']+4*(1<<30)+128*(1<<20):
        raise RuntimeError('Free memory cannot fit fixed72GiB and reserve; no pool shrinking')
    with torch.inference_mode():
        generator=torch.Generator(device='cuda').manual_seed(args.seed)
        src_x=torch.randn((2048,4096),dtype=torch.bfloat16,device='cuda',generator=generator)
        src_r=torch.randn((2048,4096),dtype=torch.bfloat16,device='cuda',generator=generator)
        weight=torch.randn((4096,),dtype=torch.bfloat16,device='cuda',generator=generator)
        pools={}
        for name in ('reference_x','reference_r','treatment_x','treatment_r'):
            pools[name]=torch.empty((1152,2049,4096),dtype=torch.bfloat16,device='cuda')
            pools[name][:,2048,:].view(torch.int16).fill_(0x3f80)
            record['resources']['after_'+name+'_allocation']=support._memory(torch);checkpoint()
        common=(pools['treatment_x'][:,:2048,:],pools['treatment_r'][:,:2048,:])
        references=(pools['reference_x'][:,:2048,:],pools['reference_r'][:,:2048,:])
        adapters.validate_capture_bindings({name:common for name in protocol.BACKENDS},common,references)
        state=dict(pools=pools,src_x=src_x,src_r=src_r,weight=weight,
            reference=(references[0][0,:2048],references[1][0,:2048]),
            guard_views=tuple(pools[name][:,2048,:] for name in
                              ('reference_x','reference_r','treatment_x','treatment_r')))
        state['full_views']=[(common[0][slot,:2048],common[1][slot,:2048]) for slot in range(1152)]
        state['row_views']={rows:[(x[:rows],r[:rows]) for x,r in state['full_views']] for rows in ROWS}
        state['pointers']=_pointers(state);state['source_hashes']=_sources(q,torch,state)
        record.update(immutable_source_hashes=state['source_hashes'],pointer_identity=state['pointers'],
            output_guard=dict(rows_per_output=1,output_buffers=4,pattern_bf16_bits='3f80'),
            reference_scope='Four output tensors retain72GiB plus36MiB guard rows; reference slot0 is populated and reused because every timed slot receives identical source inputs',
            graph_pointer_scope='Capture-time operator tensor pointers and replay/output validation; no opaque CUDA-kernel argument introspection')
        stream=torch.cuda.Stream();graphs={};pools_to_capture=protocol.POOLS if args.mode=='pilot' else (args.pool,)
        # Compile/load every reset and normalization outside CUDA capture.
        for rows in ROWS:
            x,r=state['row_views'][rows][0]
            with torch.cuda.stream(stream):
                for name in protocol.BACKENDS:
                    kernel=reset.reset_pair(x.view(torch.int16),r.view(torch.int16),src_x[:rows].view(torch.int16),src_r[:rows].view(torch.int16))
                    record.setdefault('compiled_codegen',{})[f'reset_m{rows}']=_record_codegen(kernel,f'reset_m{rows}',compiled_artifacts,rows=rows)
                    returned=bound[name].invoke(x,r,weight)
                    if name!='qualified_cpp':
                        observed=_record_codegen(returned,name,compiled_artifacts,codegen[name])
                        previous=record['compiled_codegen'].get(name)
                        if previous is not None and previous!=observed:raise RuntimeError('Original normalization changed across warmup sizes')
                        record['compiled_codegen'][name]=observed
            stream.synchronize();checkpoint()
        for pool in pools_to_capture:
            for rows in ROWS:
                geometries=[];bindings=[]
                for name in protocol.BACKENDS:
                    graphs[name,rows,pool]=_capture(torch,q,reset,bound,state,pool,name,rows,stream,record,compiled_artifacts,checkpoint,codegen,graph_metadata)
                    key=f'{name}-m{rows}-p{pool}';geometries.append(record['graphs'][key]['canonical_geometry_sha256']);bindings.append(record['capture_bindings'][key]['calls'])
                if len(set(geometries))!=1 or any(value!=bindings[0] for value in bindings[1:]):
                    raise RuntimeError('Actual geometry or capture-time dispatch addresses differ across treatments')
        record['resources']['after_all_capture']=support._memory(torch)
        if record['resources']['after_all_capture']['free_bytes']<4*(1<<30):raise RuntimeError('Post-capture headroom below4GiB')
        record['pilot_conditions']=[];record['periods']=[];checkpoint()
        try:
            if args.mode=='pilot':
                for pool in protocol.POOLS:
                    for name in protocol.BACKENDS:
                        condition=dict(backend=name,pool=pool,samples=[]);record['pilot_conditions'].append(condition)
                        for index in range(5):
                            before=_validate_all(torch,q,operator,state,graphs,pool,stream,name)
                            sample=support._measure(torch,graphs[name,2048,pool],stream,1,rows=2048)
                            measured,after=post_measure_guard(lambda:_compare_common(torch,q,state,pool,2048),lambda:_validate_all(torch,q,operator,state,graphs,pool,stream,name))
                            sample.update(index=index,pre_validation=before,measured_output=measured,validation=after,measured_output_checked_before_mutation=True)
                            condition['samples'].append(sample);checkpoint()
                conditions=[dict(backend=c['backend'],pool=c['pool'],cuda_seconds=[s['cuda_event_seconds'] for s in c['samples']],wall_seconds=[s['wall_seconds'] for s in c['samples']]) for c in record['pilot_conditions']]
                record['calibration']=protocol.derive_pilot_work(conditions);record.update(status='qualified',calibration_admitted=True)
            else:
                order=plan['timing']['orders'][str(args.seed)]['backends_by_pool'][str(args.pool)]
                for index,name in enumerate(order):
                    before=_validate_all(torch,q,operator,state,graphs,args.pool,stream,name)
                    record['active_period']=dict(index=index,backend=name,pre_validation=before);checkpoint()
                    headroom_before=support._memory(torch)
                    if headroom_before['free_bytes']<4*(1<<30):raise RuntimeError('Pre-period headroom below4GiB')
                    period=support._measure(torch,graphs[name,2048,args.pool],stream,bursts,rows=2048,telemetry_uuid=manifest['gpu']['uuid'])
                    measured,after=post_measure_guard(lambda:_compare_common(torch,q,state,args.pool,2048),lambda:_validate_all(torch,q,operator,state,graphs,args.pool,stream,name))
                    period.update(index=index,backend=name,pool=args.pool,seed=args.seed,pre_validation=before,measured_output=measured,validation=after,measured_output_checked_before_mutation=True)
                    record['periods'].append(period);record['resources']['after_last_validation']=support._memory(torch)
                    if record['resources']['after_last_validation']['free_bytes']<4*(1<<30):raise RuntimeError('Per-period headroom below4GiB')
                    period['resources']={'before_measurement':headroom_before,'after_validation':record['resources']['after_last_validation']}
                    checkpoint()
                record.update(status='measured',performance_collection=True)
            record.update(gate_passed=True,validation=dict(active_pool_outputs_bit_exact=True,reference_outputs_bit_exact=True,
                source_hashes_stable=True,source_pointers_stable=True,graph_topology_valid=True,all_three_backends_validated=True))
        except NumericalMismatch as exc:
            record.update(status='numerical_rejection',gate_passed=False,calibration_admitted=False,rejection_reason=str(exc))
            record['ineligible_period_observations']=record['periods'];record['periods']=[];checkpoint();return record
        record['resources']['after_complete']=support._memory(torch);_unchanged(q,torch,state);checkpoint()
    return record
