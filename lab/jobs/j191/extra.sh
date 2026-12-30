# Hard limits, difficult reads and difficult disks for the option --memory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
old=$(echo "$LAB_DIRS" | awk '$1 == "base" {print $2}')/target/release/quill
new=$(echo "$LAB_DIRS" | awk '$1 == "v1" {print $2}')/target/release/quill
cc -shared -fPIC -O1 "$here/shim.c" -o "$here/shim.so" -ldl
work=$(mktemp -d "$PWD/work.XXXX")
chmod 755 "$work"
"$old" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill"
# The programs run as this user again, who must reach the files.
as() { sudo -u "#$(id -u)" test -r "$1" || { echo "cannot read $1"; exit 2; }; }
as "$old"; as "$new"; as "$work/m.quill"; as "$LAB_CLIPS"
sudo systemd-run --scope -q -p Delegate=yes python3 -I "$here/attack.py" "$old" "$new" "$work/m.quill" "$LAB_CLIPS" "$(id -u)" least-44-2 least-44-8 least-44-16
