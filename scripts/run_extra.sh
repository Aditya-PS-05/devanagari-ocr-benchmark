#!/bin/bash
cd ~/ocr-bench || exit 1
for c in clean blur noise lowdpi; do
  PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model got --imgdir images/$c --tag $c
done
PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model got --imgdir real/images --gt real/gt.json --tag real
PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model mistral --imgdir real/images --gt real/gt.json --tag real
PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model gemini --imgdir images/clean --tag clean
PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model gemini --imgdir real/images --gt real/gt.json --tag real
echo ALL_EXTRA_DONE
