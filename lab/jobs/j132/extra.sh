set -euo pipefail
python3 -I "$(cd "$(dirname "$0")" && pwd)/same.py"
