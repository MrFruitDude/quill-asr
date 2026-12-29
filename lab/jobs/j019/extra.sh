# How many softmax weights of the encoder's attention are not zero, on a few clips.
folder=$(echo "$LAB_DIRS" | awk '$1 == "v4" { print $2 }')
"$folder/target/release/quill" --model "$LAB_MODEL" --bits 4 --language en "$LAB_CLIPS/long25.wav" 2>&1 >/dev/null | grep zeros | tail -1
"$folder/target/release/quill" --model "$LAB_MODEL" --bits 4 --language en "$LAB_CLIPS/mid11.wav" 2>&1 >/dev/null | grep zeros | tail -1
