#!/usr/bin/env bash
# m4_lenh1024_pipeline.sh — 梯3：ViT-L/16@1024 导出 → parity → 全库重提 → M4 复测
# 2026-07-19 挂后台无人值守（决策 8 梯3；用户裁定：机械活后台跑）。
# 已知坑：DatasetBuilder 主流程结束后进程悬挂（ONNX 清理期）——run_dotnet 看门狗
# 检测到 GATE 打印后等 30s 再 kill；M4 复测前校验双路 CLS 覆盖 9418。
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO"
: "${PHOTODB_ROOT:?请设置 PHOTODB_ROOT（PhotoDB 资产根目录）}"
export PYTHONUTF8=1
PY=Tools/.venv/Scripts/python.exe
TRAIN_ROOT="$PHOTODB_ROOT/derived/pipeline/train"
ONNX="$PHOTODB_ROOT/references/models/dinov3_vitl16_1024.onnx"
MANIFEST="$PHOTODB_ROOT/config/manifest.2026-07-19.json"
LEGACY_SOURCE="$PHOTODB_ROOT/sources/20240212"
PHOTOS_DB="$PHOTODB_ROOT/derived/database/photos_dataset.db"
export PHOTOS_DB
MID=~/.cache/modelscope/hub/models/facebook/dinov3-vitl16-pretrain-lvd1689m   # HF 门控 401，走本机 ModelScope 缓存（梯2 同款）
NEWID=dinov3_vitl16_f32_1024_v1
LOGD="$TRAIN_ROOT/m4_lenh1024"
mkdir -p "$LOGD"

run_dotnet() {  # $1=log 文件，其余=命令；GATE 出现即收尾
  local log="$1"; shift
  "$@" > "$log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if grep -q "GATE" "$log" 2>/dev/null; then sleep 30; kill $pid 2>/dev/null; break; fi
    sleep 15
  done
  wait $pid 2>/dev/null
  grep -E "GATE|ERROR|FAIL" "$log" | tail -5
}

echo "===== [1/4] export ViT-L@1024 ====="
if [ -f "$ONNX" ] && [ "${FORCE_EXPORT:-0}" != "1" ]; then
  echo "已存在 $ONNX，跳过 export/parity（FORCE_EXPORT=1 强制重导）"
else
  "$PY" Training/onnx/export_dinov3_onnx.py --model-id "$MID" --output "$ONNX" --image-size 1024 || exit 1
  echo "===== [2/4] parity ====="
  "$PY" Training/onnx/verify_onnx_parity.py --model-id $MID --onnx "$ONNX" --image-size 1024 --samples 100 || exit 1
fi

echo "===== [3/4] 全库重提（manifest + 旧批） ====="
run_dotnet "$LOGD/extract_manifest.log" dotnet run --project Training/DatasetBuilder -- \
  --manifest "$MANIFEST" \
  --model-file "$ONNX" --model-id $NEWID --no-patch
run_dotnet "$LOGD/extract_20240212.log" dotnet run --project Training/DatasetBuilder -- \
  "$LEGACY_SOURCE" --db "$PHOTOS_DB" \
  --model-file "$ONNX" --model-id $NEWID --no-patch

echo "===== [4/4] 覆盖校验 + M4 复测 ====="
"$PY" - <<'EOF'
import os, sqlite3, sys
db = os.environ["PHOTOS_DB"].replace("\\", "/")
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
cov = {m: n for m, n in c.execute(
    "SELECT model_id, COUNT(*) FROM photo_features WHERE model_id LIKE 'dinov3_vitl16_f32_1024%' GROUP BY model_id")}
print("coverage:", cov)
need = {'dinov3_vitl16_f32_1024_v1': 9418, 'dinov3_vitl16_f32_1024_v1+clhe2.0ycc1.0': 9418}
sys.exit(0 if all(cov.get(k, 0) >= v for k, v in need.items()) else 1)
EOF
if [ $? -ne 0 ]; then echo "[ERROR] 覆盖不足，M4 不跑"; exit 1; fi

"$PY" Training/train/m4_baseline.py --model-id "dinov3_vitl16_f32_1024_v1+clhe2.0ycc1.0" \
  --out "$LOGD"
echo "===== 梯3 管线完成 ====="
