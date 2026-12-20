"""Make timestamped contact sheets for independent native-frame visual review."""
import argparse
from pathlib import Path

import av
from PIL import Image, ImageDraw


def save_page(frames, output):
    cell_width, cell_height, columns = 190, 218, 6
    sheet = Image.new("RGB", (cell_width*columns, cell_height*((len(frames)+columns-1)//columns)), "#171717")
    draw = ImageDraw.Draw(sheet)
    for index, (native_index, instant, image) in enumerate(frames):
        x, y = index % columns * cell_width, index // columns * cell_height
        draw.text((x+4, y+3), f"{instant:.3f}s  #{native_index}", fill="white")
        sheet.paste(image, (x+(cell_width-image.width)//2, y+20))
    sheet.save(output, quality=91)


def source_sheets(video, destination, start=0, end=None, step=0.5):
    destination.mkdir(parents=True, exist_ok=True)
    frames, page = [], 1
    next_time = start
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            instant = float(frame.pts * frame.time_base)
            if end is not None and instant >= end:
                break
            if instant < next_time - 1e-8:
                continue
            image = frame.to_image()
            image.thumbnail((181, 194))
            frames.append((index, instant, image))
            if step:
                while next_time <= instant + 1e-8:
                    next_time += step
            if len(frames) == 30:
                save_page(frames, destination / f"{video.stem}_{page:02d}.jpg")
                frames.clear()
                page += 1
    if frames:
        save_page(frames, destination / f"{video.stem}_{page:02d}.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--step", type=float, default=0.5)
    args = parser.parse_args()
    if args.step < 0 or args.start < 0 or args.end is not None and args.end <= args.start:
        parser.error("Expected an ordered source range and nonnegative step")
    source_sheets(args.video, args.output, args.start, args.end, args.step)
