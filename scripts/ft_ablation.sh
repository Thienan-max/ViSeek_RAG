#!/usr/bin/env bash
# Chạy chuỗi ablation fine-tune (train -> đánh giá test) nối tiếp; cấu hình nào lỗi thì ghi lại và chạy tiếp.
#   bash scripts/ft_ablation.sh            (từ thư mục gốc đồ án)
cd "$(dirname "$0")/.."
mkdir -p data/finetune/logs
run() {  # run <tên> <tham số train...>
  local name=$1; shift
  echo "=== $(date +%H:%M) BẮT ĐẦU $name"
  if python -X utf8 scripts/ft_train.py --name "$name" "$@" > "data/finetune/logs/$name.train.log" 2>&1; then
    tail -n 1 "data/finetune/logs/$name.train.log"
    if [ -f "data/finetune/runs/$name/best.pt" ]; then
      python -X utf8 scripts/ft_eval.py --run "$name" > "data/finetune/logs/$name.eval.log" 2>&1 \
        && tail -n 5 "data/finetune/logs/$name.eval.log" || echo "!!! ĐÁNH GIÁ LỖI $name"
    else
      echo "!!! $name không vượt zero-shot trên val, không có best.pt"
    fi
  else
    echo "!!! TRAIN LỖI $name"; tail -n 5 "data/finetune/logs/$name.train.log"
  fi
}
run inbatch_l4 --neg inbatch --train_layers 4
run kg_l4      --neg kg      --train_layers 4
run gallery_l4 --neg gallery --train_layers 4
run head       --neg inbatch --train_layers 0
echo "=== $(date +%H:%M) HẾT CHUỖI"
