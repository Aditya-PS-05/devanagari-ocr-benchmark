#!/bin/bash
# One model on disk/RAM at a time: Qwen3-VL fully -> delete -> olmOCR fully -> delete
cd ~/ocr-bench || exit 1
for c in clean blur noise lowdpi; do
  PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model qwen3vl --imgdir images/$c --tag $c
done
PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model qwen3vl --imgdir real/images --gt real/gt.json --tag real
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct
echo QWEN_DONE_DELETED

for c in clean blur noise lowdpi; do
  PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model olmocr --imgdir images/$c --tag $c
done
PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model olmocr --imgdir real/images --gt real/gt.json --tag real
rm -rf ~/.cache/huggingface/hub/models--allenai--olmOCR-7B-0225-preview
echo ALL_LOCAL_DONE
