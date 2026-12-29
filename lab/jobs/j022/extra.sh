# What the CPU offers, and the machine code of the largest product loop.
lscpu | grep -iE 'model name|^L1d|^L2|^L3|MHz' || true
grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E 'avx512|avx_vnni|vnni|gfni|amx' | tr '\n' ' '; echo
dir=$(awk '$1=="v1"{print $2}' <<< "$LAB_DIRS")
bin=$(ls -t "$dir"/target/release/quill "$dir"/target/release/examples/kernel_bench 2>/dev/null | head -1)
echo "binary: $(basename "$bin")"
objdump -d --no-show-raw-insn -M intel "$bin" > code.txt
# Blocks between two backward jumps that hold at least 24 products of 512 bits.
awk '/^[0-9a-f]+ </{print_it();n=0;c=0;next} {l[n++]=$0} /vpdpbusd zmm/{c++} /\tj[a-z]+ /{print_it();n=0;c=0} function print_it(i){if(c>=24&&shown<2){shown++;print "---- loop with " c " products, " n " lines";for(i=0;i<n;i++)print l[i]}}' code.txt | cut -c1-110 | head -150
echo "vpdpbusd: 512 bits $(grep -c 'vpdpbusd zmm' code.txt), 256 bits $(grep -c 'vpdpbusd.*ymm' code.txt)"
