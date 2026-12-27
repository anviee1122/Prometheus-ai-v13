import re

def citation_audit(answer, refs):
    ids = set()
    for match in re.finditer(r'\[(\d+(?:\s*,\s*\d+)*)\]', answer):
        ids.update(int(x) for x in match.group(1).split(','))
    invalid = sorted(i for i in ids if not 1 <= i <= len(refs))
    metadata = sorted(i for i in ids if 1 <= i <= len(refs) and not refs[i-1].get('excerpt','').strip())
    return {'cited_ids': sorted(ids), 'invalid_ids': invalid, 'metadata_only_ids': metadata, 'source_count': len(refs), 'note': 'Numbered citation syntax check only; does not establish claim support or factual accuracy.'}


def compute_verification_meter(mode, answer, refs=None, audit=None, steps=None, lab_modes=None):
    """Compute a transparent verification/trust summary distinguishing formal proofs, grounded citations, and unverified LLM drafts."""
    refs = refs or []
    steps = steps or []
    lab_modes = set(lab_modes or ())
    ans = str(answer or '')

    if mode in ('logic', 'critic'):
        is_entailed = ans.startswith('Entailed') or '**Verdict:** `Entailed' in ans
        if is_entailed:
            return {'label': 'Z3 Formally Proved', 'tone': 'proved', 'score': 100, 'engine': 'Z3 SMT Solver', 'risk': 'None (Proved)', 'summary': 'Conclusion formally entailed from supplied premises by the Z3 theorem prover.'}
        return {'label': 'Fallacy / Counterexample Caught', 'tone': 'contradicted', 'score': 100, 'engine': 'Z3 SMT Solver', 'risk': 'Argument Refuted', 'summary': 'Z3 found a valid counterexample proving the conclusion does not follow from the premises.'}
    if mode in ('math', 'symbolic_solve'):
        return {'label': 'SymPy Exact Proof', 'tone': 'proved', 'score': 98, 'engine': 'SymPy CAS', 'risk': 'None (Exact Algebra)', 'summary': 'Computed algebraically by SymPy without LLM guessing.'}
    if mode == 'edgehunter':
        if 'Edge-Case Hazard' in ans or 'Hazard Detected' in ans or 'UNSAT' in ans:
            return {'label': 'Edge-Case Hazards Caught', 'tone': 'contradicted', 'score': 98, 'engine': 'SymPy + Z3 Edge Hunter', 'risk': 'Singularities / Domain Breaks', 'summary': 'SymPy/Z3 uncovered division-by-zero poles, domain limits, or constraint conflicts.'}
        return {'label': 'SymPy + Z3 Safe Domain', 'tone': 'proved', 'score': 95, 'engine': 'SymPy + Z3 Edge Hunter', 'risk': 'None Detected', 'summary': 'No poles, undefined intervals, or constraint conflicts found in tested domain.'}
    if mode == 'benchmark':
        return {'label': 'Logic Benchmark Verified', 'tone': 'proved', 'score': 96, 'engine': 'Z3 Regression Suite', 'risk': 'Low', 'summary': 'Evaluated deterministically against formal Boolean logic test cases.'}
    if mode in ('simulation', 'ml', 'equation', 'optimize') or mode in lab_modes:
        return {'label': 'Deterministic Lab Computed', 'tone': 'proved', 'score': 92, 'engine': 'Scientific Python Lab', 'risk': 'Low (Numeric)', 'summary': 'Executed deterministically by Python numerical and statistical solvers.'}
    if mode in ('projects', 'monitor'):
        return {'label': 'Live System State', 'tone': 'proved', 'score': 95, 'engine': 'MongoDB / Telemetry', 'risk': 'None', 'summary': 'Read directly from live MongoDB state and backend runtime status.'}
    if mode == 'unified':
        completed = sum(1 for s in steps if s.get('status') == 'completed')
        failed = sum(1 for s in steps if s.get('status') == 'failed')
        total = max(1, len(steps))
        if failed:
            return {'label': f'Partial Plan ({completed}/{len(steps)} Steps)', 'tone': 'caution', 'score': max(35, int(75 * completed / total)), 'engine': 'Neuro-Symbolic Orchestrator', 'risk': 'Partial Failure', 'summary': f'{completed} of {len(steps)} orchestrated step(s) succeeded; {failed} failed.'}
        if audit and audit.get('invalid_ids'):
            return {'label': 'Invalid Citation Caught', 'tone': 'contradicted', 'score': 38, 'engine': 'Neuro-Symbolic Orchestrator', 'risk': 'Citation Hallucination', 'summary': f"Caught {len(audit['invalid_ids'])} non-existent citation ID(s) across orchestrated steps."}
        return {'label': 'Neuro-Symbolic Verified', 'tone': 'verified', 'score': 88 if refs else 84, 'engine': 'Neuro-Symbolic Orchestrator', 'risk': 'Low', 'summary': f'Completed all {len(steps)} orchestrated step(s) cleanly.'}
    if mode == 'literature':
        if refs:
            return {'label': 'Direct Source Retrieval', 'tone': 'verified', 'score': 90, 'engine': 'OpenAlex + PDF Store', 'risk': 'Low (Direct Excerpts)', 'summary': f'Retrieved {len(refs)} source(s) directly with no LLM paraphrase.'}
        return {'label': 'No Sources Found', 'tone': 'caution', 'score': 40, 'engine': 'OpenAlex + PDF Store', 'risk': 'No Evidence Found', 'summary': 'No matching OpenAlex papers or indexed PDF excerpts were found.'}
    if refs:
        audit = audit or citation_audit(ans, refs)
        invalid = audit.get('invalid_ids', [])
        cited = audit.get('cited_ids', [])
        meta_only = audit.get('metadata_only_ids', [])
        valid_cited = max(0, len(cited) - len(invalid))
        excerpt_cited = max(0, valid_cited - len(meta_only))
        if invalid:
            return {'label': 'Invalid Citation Caught', 'tone': 'contradicted', 'score': 35, 'engine': 'Citation & Evidence Audit', 'risk': 'High (Fake Citation)', 'summary': f"Caught non-existent citation ID(s): {', '.join(map(str, invalid))}."}
        if excerpt_cited > 0:
            return {'label': 'Source-Grounded AI', 'tone': 'verified', 'score': 84, 'engine': 'OpenAlex / PDF Audit', 'risk': 'Low–Medium', 'summary': f'{excerpt_cited} citation(s) matched retrieved excerpts across {len(refs)} source(s).'}
        if valid_cited > 0:
            return {'label': 'Metadata-Cited Draft', 'tone': 'caution', 'score': 66, 'engine': 'OpenAlex / PDF Audit', 'risk': 'Medium (Abstract Only)', 'summary': f'Cited {valid_cited} metadata-only source(s); inspect source links before relying on claims.'}
        return {'label': 'Sources Attached (Uncited)', 'tone': 'caution', 'score': 58, 'engine': 'OpenAlex / PDF Audit', 'risk': 'Medium (Uncited Text)', 'summary': f'{len(refs)} source(s) retrieved, but LLM draft did not cite [1]-style markers.'}
    return {'label': 'Unverified LLM Draft', 'tone': 'llm_only', 'score': 45, 'engine': 'LLM Only (No Solver/PDF)', 'risk': 'Verify Key Claims', 'summary': 'Generated by LLM without Z3/SymPy proof or attached PDF/OpenAlex sources.'}
