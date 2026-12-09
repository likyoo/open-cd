"""Bounded schema correction with immutable author inputs and retained proposals."""
import json
from pathlib import Path

from .discovery import write_json
from .paper_training import validate_training_spec


class ProtocolEvidenceMissing(ValueError):
    pass


def output_evidence_refs(value, sources: dict) -> list[str]:
    if isinstance(value,str):
        quote=value
        if len(quote.strip())<8: raise ValueError('output_evidence needs an exact source quote of at least 8 characters')
        refs=[path for path,text in sources.items() if quote in text]
    elif isinstance(value,dict):
        path,quote=value.get('path'),value.get('quote')
        if not isinstance(path,str) or not isinstance(quote,str) or len(quote.strip())<8:
            raise ValueError('output_evidence object requires string path and exact quote')
        refs=[path] if path in sources and quote in sources[path] else []
    else:
        raise ValueError('output_evidence must be a quote string or {path,quote} object')
    if not refs: raise ValueError('output_evidence path/quote does not match provided author source verbatim')
    return refs


def validate_choice(choice: dict, sources: dict, candidates: dict) -> None:
    if not isinstance(choice,dict): raise ValueError('Proposal must be a JSON object')
    if 'key' not in choice: raise ValueError('key must be explicitly supplied (null is allowed)')
    if choice.get('key') is None: return
    if 'output_index' not in choice: raise ValueError('output_index must be explicitly supplied (null is allowed)')
    if choice['key'] not in candidates: raise ValueError('Unknown model key; choose an evidenced available model or null')
    index=choice.get('output_index')
    if index is not None and type(index) is not int: raise ValueError('output_index must be integer or null')
    if type(choice.get('channels')) is not int or choice['channels'] not in (1,2): raise ValueError('channels must be integer 1 or 2')
    mode=choice.get('input_mode','pair')
    if mode not in {'pair','tuple'}: raise ValueError('input_mode must be pair or tuple')
    if mode=='tuple':
        cite=choice.get('input_evidence',{})
        if len(cite.get('quote','').strip())<8 or cite['quote'] not in sources.get(cite.get('path'),''):
            raise ValueError('Tuple calling convention requires exact source evidence')
    kind=choice.get('output_kind','logits')
    if kind not in {'logits','probabilities'} or (kind=='probabilities' and choice['channels']!=1):
        raise ValueError('Unsupported output semantics')
    kwargs=choice.get('constructor_kwargs',{})
    if not isinstance(kwargs,dict) or any(not isinstance(k,str) or not k.isidentifier() for k in kwargs): raise ValueError('Invalid constructor kwargs')
    from .spatial_protocol import validate_spatial
    validate_spatial(choice.get('spatial_protocol'),sources)
    output_evidence_refs(choice.get('output_evidence'),sources)
    validate_training_spec(choice.get('training_loss'),sources)
    if index is None and choice['training_loss'].get('output_indices') is not None:
        raise ValueError('Tensor output cannot use indexed supervision')


def request_choice(request, messages: list[dict], sources: dict, candidates: dict, directory: Path) -> dict:
    conversation=list(messages)
    for number in range(1,4):
        raw=request(conversation)
        (directory/f'pair-choice-{number}.raw.txt').write_text(raw,encoding='utf-8')
        try:
            choice=json.loads(raw)
            write_json(directory/f'pair-choice-{number}.json',choice)
            write_json(directory/'pair-choice.json',choice)
            validate_choice(choice,sources,candidates)
        except (ValueError,KeyError,TypeError) as error:
            write_json(directory/f'pair-choice-{number}.error.json',{'attempt':number,'type':type(error).__name__,'error':str(error)})
            conversation.extend([{'role':'assistant','content':raw},{'role':'user','content':
                'Correct only this JSON schema/provenance error: '+str(error)+
                '. Reuse the same supplied author sources. Do not modify author code or infer unknown supervision. '+
                'output_weights must be a positive finite number per supervised output. Null/empty weights are invalid; '+
                'state unit weights only when the actual loss call is unweighted. If evidence is insufficient return key:null.'}])
        else:
            write_json(directory/'pair-choice-result.json',{'status':'schema_valid','attempts':number})
            return choice
    write_json(directory/'pair-choice-result.json',{'status':'needs_evidence','attempts':3})
    raise ProtocolEvidenceMissing('Pair protocol schema invalid after 3 bounded proposals; retained evidence requires review')
