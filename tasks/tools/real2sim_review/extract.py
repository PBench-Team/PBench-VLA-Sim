"""提取对照视频证据；用仿真仓解释器运行，不执行仿真。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--task', choices=['microwave', 'toaster_v2'], required=True)
    ap.add_argument('--clip', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--frames', type=int, nargs='*', default=[])
    args = ap.parse_args()
    manifest = json.loads((args.bundle / 'manifest.json').read_text())
    clip = next(c for c in manifest['clips'] if c['task'] == args.task and c['clip'] == args.clip)
    lo, hi = clip['span']
    if any(f < lo or f > hi for f in args.frames):
        ap.error('指定真机帧必须位于 span 内；BRIDGE 用视频帧索引区分')
    fps, n, lead = clip['fps'], clip['frames'], clip['lead']
    selected = set(range(0, n, max(1, round(fps)))) | {n - 1, lead, lead + hi - lo}
    for f in args.frames:
        selected.add(lead + f - lo)
    for key in clip.get('keys', []):
        for f in (key.get('frame'), key.get('end')):
            if f is not None:
                selected.update(lead + int(f) - lo + delta for delta in (-6, -3, 0, 3, 6))
    selected = {k for k in selected if 0 <= k < n}
    args.out.mkdir(parents=True, exist_ok=True)
    reader = imageio.get_reader(args.bundle / clip['video'], ffmpeg_params=['-threads', '1'])
    frames, index, decoded = [], [], 0
    try:
        for k, data in enumerate(reader):
            decoded += 1
            if k not in selected:
                continue
            raw = lo + k - lead
            real, bridge = min(hi, max(lo, raw)), not lo <= raw <= hi
            name = f'frame_{k:05d}.jpg'
            im = Image.fromarray(data)
            im.save(args.out / name, quality=92)
            thumb = Image.new('RGB', (640, 360), 'white')
            thumb.paste(im.resize((640, 336)), (0, 0))
            ImageDraw.Draw(thumb).text((5, 338), f'video {k} / real {real}' + (' BRIDGE' if bridge else ''), fill='black')
            frames.append(thumb)
            index.append({'video_frame': k, 'real_frame': real, 'bridge': bridge, 'file': name})
    finally:
        reader.close()
    if decoded != n:
        raise ValueError(f'视频帧数不符：解码 {decoded}，manifest {n}')
    for start in range(0, len(frames), 8):
        chunk = frames[start:start + 8]
        sheet = Image.new('RGB', (1280, 360 * ((len(chunk) + 1) // 2)), 'white')
        for j, im in enumerate(chunk):
            sheet.paste(im, ((j % 2) * 640, (j // 2) * 360))
        sheet.save(args.out / f'sheet_{start // 8 + 1:02d}.jpg', quality=90)
    result = {'task': args.task, 'clip': args.clip, 'video': str((args.bundle / clip['video']).resolve()),
              'decoded_frames': decoded, 'fps': fps, 'span': [lo, hi], 'lead': lead, 'samples': index}
    (args.out / 'index.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f'{args.task}/{args.clip}: 完整解码 {decoded} 帧，保存 {len(index)} 张证据至 {args.out}')


if __name__ == '__main__':
    main()
