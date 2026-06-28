#!/bin/bash
cd ~/ocr-bench || exit 1
for m in gpt claude llamaparse; do
  PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model $m --imgdir images/clean --tag clean
  PYTHONUNBUFFERED=1 ~/ocrenv/bin/python runner.py --model $m --imgdir real/images --gt real/gt.json --tag real
done
echo ALL_FRONTIER_DONE
