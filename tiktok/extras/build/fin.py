"""master -> the file TikTok gets: standard color (bio_ending.py's own setting), a cover frame with his eyes open first, the end card as drawn.   fin.py <name>"""
import os, subprocess, sys
from bio_ending import TO_STANDARD
from cfg import V
N = {'four-thousand-a-month': ('15', 32), 'found-a-job': ('14', 28), 'thirteen-months': ('18', 32), 'full-time-job-masters': ('20', 12), 'rating-can-still-be-no': ('07', None),
     'six-million-veterans': ('17', 20), 'built-this-for-you': ('21', 4), 'eligible-not-entitled': ('23', 4), 'laptop-in-the-truck': ('11', 28), 'months-back-counselor': ('13', 48)}
n = sys.argv[1]; day, cov = N[n]; P = 568 if day == '07' else V[day]['P']; src = f'/tmp/tt/m/{n}.mp4'; hdr = day not in ('18', '20')
his = f'[0:v]trim=end_frame={P},setpts=PTS-STARTPTS'
if cov is not None:
    his = (f'[0:v]split[c0][r0];[c0]trim=start_frame={cov}:end_frame={cov + 1},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=1[c];'
           f'[r0]trim=start_frame=2:end_frame={P},setpts=PTS-STARTPTS[r];[c][r]concat=n=2:v=1')
fc = (f"{his},setsar=1,{TO_STANDARD if hdr else ''}format=yuv420p[a];[1:v]scale=1080:1920:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1[b];[a][b]concat=n=2:v=1[v]")
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-loop', '1', '-framerate', '30', '-t', '2.2', '-i', '/tmp/tt/main/tools/tiktok/end-card.png', '-filter_complex', fc,
    '-map', '[v]', '-map', '0:a', '-c:v', 'libx264', '-preset', 'medium', '-crf', '15', '-profile:v', 'high', '-g', '60', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
    '-color_range', 'tv', '-c:a', 'copy', '-r', '30', '-movflags', '+faststart', f'/tmp/tt/x/{n}/{n}.mp4'], check=True)
print(n, round(os.path.getsize(f'/tmp/tt/x/{n}/{n}.mp4') / 1e6, 1), 'MB', flush=True)
