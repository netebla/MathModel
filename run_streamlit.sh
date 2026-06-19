#!/bin/bash
# Запуск Supply Chain Lab ВНЕ iCloud.
# Рабочая копия: ~/.supply-lab-run (не в Documents/iCloud).
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
RUN="${SUPPLY_LAB_RUN:-$HOME/.supply-lab-run}"
VENV="${SUPPLY_LAB_VENV:-$HOME/.venvs/supply-lab}"
DATA_DIR="$RUN/data"
XLSX_LOCAL="$DATA_DIR/skuderia.xlsx"
XLSX_SRC="$SRC/Скудерия - рабочая телица цепи поставок.xlsx"

mkdir -p "$DATA_DIR" "$RUN/supply_lab"

# Защита локальных каталогов от iCloud
if [[ -f "$RUN/protect_local.sh" ]]; then
  bash "$RUN/protect_local.sh"
else
  xattr -w com.apple.fileprovider.ignore#P 1 "$RUN" 2>/dev/null || true
  xattr -w com.apple.fileprovider.ignore#P 1 "$DATA_DIR" 2>/dev/null || true
  xattr -w com.apple.fileprovider.ignore#P 1 "$VENV" 2>/dev/null || true
fi

# Синхронизация кода из iCloud (с таймаутом; пропускает недоступные файлы)
if command -v brctl >/dev/null 2>&1; then
  brctl download "$SRC" 2>/dev/null || true
fi

echo "-> Синхронизация кода в $RUN ..."
if command -v rsync >/dev/null 2>&1; then
  rsync -a --timeout=120 \
    --exclude '.venv' --exclude '__pycache__' --exclude '.git' \
    --exclude '.ipynb_checkpoints' --exclude 'sim_output' \
    --ignore-errors \
    "$SRC/app.py" "$SRC/sim.py" "$SRC/requirements.txt" \
    "$SRC/run_streamlit.sh" "$SRC/protect_local.sh" \
    "$SRC/supply_lab/" \
    "$RUN/" 2>/dev/null || true
fi

# Копируем скрипт защиты, если его ещё нет
cp -f "$SRC/protect_local.sh" "$RUN/protect_local.sh" 2>/dev/null || true
chmod +x "$RUN/protect_local.sh" "$RUN/run_streamlit.sh" 2>/dev/null || true

# Excel — только в локальную data/, не в /tmp
if [[ ! -s "$XLSX_LOCAL" ]] && [[ -f "$XLSX_SRC" ]]; then
  echo "-> Копирую Excel в $XLSX_LOCAL (до 120 сек)..."
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --timeout=120 "$XLSX_SRC" "$XLSX_LOCAL" 2>/dev/null || true
  else
    cp -f "$XLSX_SRC" "$XLSX_LOCAL" 2>/dev/null || true
  fi
  xattr -w com.apple.fileprovider.ignore#P 1 "$XLSX_LOCAL" 2>/dev/null || true
fi

if [[ ! -f "$RUN/sim.py" ]] || [[ ! -s "$RUN/sim.py" ]]; then
  echo "Ошибка: $RUN/sim.py пуст или отсутствует."
  echo "В Finder: ПКМ на папке «Матмодели» → «Загрузить сейчас», затем снова ./run_streamlit.sh"
  exit 1
fi

if [[ ! -s "$XLSX_LOCAL" ]]; then
  echo "Внимание: Excel не скопирован ($XLSX_LOCAL)."
  echo "Finder → ПКМ на xlsx → «Загрузить сейчас», затем:"
  echo "  cp \"$XLSX_SRC\" \"$XLSX_LOCAL\""
fi

if [[ ! -x "$VENV/bin/streamlit" ]]; then
  echo "-> Создаю venv $VENV ..."
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -r "$RUN/requirements.txt"
fi

echo "-> Streamlit: http://localhost:8501"
cd "$RUN"
export PYTHONPATH=.
export SUPPLY_LAB_XLSX="$XLSX_LOCAL"
exec "$VENV/bin/streamlit" run app.py --server.headless true "$@"
