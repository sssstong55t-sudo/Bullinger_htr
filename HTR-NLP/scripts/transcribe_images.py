"""Recognize cropped manuscript line images with Bullinger TrOCR."""
import argparse,hashlib,json
from pathlib import Path

from download_public_trocr import MODEL_DIR, MODEL_ID, MODEL_REVISION, TOKENIZER_DIR

from trocr_page_decode import decode_page_lines

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--model-dir',type=Path,help='Complete local TrOCR checkpoint')
    source.add_argument('--public-trocr',action='store_true',help='Use the pinned public Bullinger TrOCR (default)')
    p.add_argument('--config',type=Path,default=None)
    p.add_argument('--images',type=Path,nargs='+',required=True,help='Cropped line images, not whole letter pages')
    p.add_argument('--output',type=Path,required=True,help='New JSONL output file')
    p.add_argument('--save-candidates',action='store_true',help='Save eight beam candidates for fixed LM reranking')
    p.add_argument('--retry-token-limit',action='store_true',help='Retry a single best prediction if it reaches the token limit')
    p.add_argument('--language',choices=['de','la'],help='Known line language, required for saved candidates')
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    a=p.parse_args()
    use_public_model = a.model_dir is None
    if a.save_candidates and not a.language:p.error('--language is required for reranking candidates')
    if a.save_candidates and a.retry_token_limit:p.error('--retry-token-limit is for single predictions')
    if a.output.exists():p.error('Output already exists; choose a new path')
    if use_public_model:
        a.model_dir=MODEL_DIR
        if not (MODEL_DIR/'pytorch_model.bin').is_file() or not (TOKENIZER_DIR/'vocab.json').is_file():
            p.error('Run scripts/download_public_trocr.py first')
    if not a.model_dir.is_dir():p.error('Model directory does not exist')
    for image in a.images:
        if not image.is_file():p.error('Missing image: '+str(image))
    default_config=Path(__file__).resolve().parents[1]/'configs/htr_inference.json'
    cfg=json.loads((a.config or default_config).read_text())
    params={k:cfg[k] for k in ['num_beams','max_new_tokens','do_sample','use_cache']}
    if use_public_model and a.config is None:
        params['use_cache']=True
    import torch
    from PIL import Image
    from transformers import RobertaTokenizerFast, TrOCRProcessor, ViTImageProcessor, VisionEncoderDecoderModel
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if use_public_model:
        tokenizer=RobertaTokenizerFast.from_pretrained(TOKENIZER_DIR,local_files_only=True)
        image_processor=ViTImageProcessor.from_pretrained(MODEL_DIR,local_files_only=True)
        processor=TrOCRProcessor(image_processor=image_processor,tokenizer=tokenizer)
    else:
        processor=TrOCRProcessor.from_pretrained(str(a.model_dir),local_files_only=True,use_fast=False)
    model=VisionEncoderDecoderModel.from_pretrained(str(a.model_dir),local_files_only=True).to(device).eval()
    if use_public_model:
        model.generation_config.decoder_start_token_id=model.config.decoder_start_token_id
        model.generation_config.pad_token_id=tokenizer.pad_token_id
        model.generation_config.eos_token_id=tokenizer.sep_token_id
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as out,torch.inference_mode():
        for i,path in enumerate(a.images,1):
            with Image.open(path) as im: pixels=processor(images=im.convert('RGB'),return_tensors='pt').pixel_values.to(device)
            used_params = params
            if a.retry_token_limit:
                (text, used_params), = decode_page_lines(model, processor, pixels, params)
            else:
                generated=model.generate(pixels,**params,num_return_sequences=8 if a.save_candidates else 1,return_dict_in_generate=True,output_scores=a.save_candidates)
                texts=[t.strip() for t in processor.batch_decode(generated.sequences,skip_special_tokens=True)]
                text=texts[0]
            row={'line_id':str(path),'image':str(path.resolve()),'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'text':text,'text_source':'htr_output','model_directory':str(a.model_dir.resolve()),'generation':used_params,'verification_status':'Unverified HTR output'}
            if use_public_model:row.update(model_id=MODEL_ID,model_revision=MODEL_REVISION)
            if a.language:row['language']=a.language
            if a.save_candidates:row['candidates']=[{'text':t,'model_score':score} for t,score in zip(texts,generated.sequences_scores.cpu().tolist())]
            out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush();print(f'{i}/{len(a.images)}: {text}',flush=True)

if __name__=='__main__':main()
