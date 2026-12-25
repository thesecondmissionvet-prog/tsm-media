cd /tmp/tt/sw; [ $1 = 07 ] && python3 swap7.py render /tmp/tt/m/$2.part.mp4 || python3 swap.py render $1 /tmp/tt/m/$2.part.mp4
mv /tmp/tt/m/$2.part.mp4 /tmp/tt/m/$2.mp4 2>/dev/null
