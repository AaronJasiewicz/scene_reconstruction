"""Show the shared mesh projections and remaining visible gaps at native image scale."""
import cv2
import numpy as np
from PIL import Image, ImageDraw


def write_panels(path, panels):
    """Write one ordered sheet of seed, E8.1 and reviewed mesh projections for both wrists per object."""
    from wrist_reconstruction.observation.visibility import SIDES
    titles = ["1  E6 seed", "2  Paired-end seed", "3  E8.1 proposal", "4  Reviewed mesh"]
    strips = []
    for name, stages in panels.items():
        for i, side in enumerate(SIDES):
            observed = stages[0][i][1]
            y, x = np.nonzero(observed)
            pad = max(10, int(.12 * max(np.ptp(x), np.ptp(y))))
            crop = (max(0, x.min()-pad), max(0, y.min()-pad),
                    min(observed.shape[1], x.max()+pad+1), min(observed.shape[0], y.max()+pad+1))
            row = []
            for title, stage in zip(titles, stages):
                rgb, mask, footprint, missing, segments = stage[i]
                image = rgb.copy()
                image[footprint] = np.rint(.55*image[footprint]+.45*np.array([45,170,235])).astype(np.uint8)
                for region, color in [(mask, (55,248,122)), (footprint, (58,187,255))]:
                    contours, _ = cv2.findContours(region.astype('uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(image, contours, -1, color, 1)
                image[missing] = [255,98,57]
                for j, (uv, supported) in enumerate(segments):
                    color = (255, 234, 30) if j == 0 else (243, 97, 255)
                    if supported is not None:
                        cv2.line(image, uv, supported, color, 1)
                        cv2.circle(image, supported, 2, color, -1)
                    marker = cv2.MARKER_CROSS if j == 0 else cv2.MARKER_TILTED_CROSS
                    cv2.drawMarker(image, uv, color, marker, 7, 1)
                tile = Image.new("RGB",(340,260),"#1d2831")
                snippet = Image.fromarray(image).crop(crop)
                scale = min(338 / snippet.width, 212 / snippet.height)
                snippet = snippet.resize((round(snippet.width * scale), round(snippet.height * scale)),
                                         getattr(Image, "Resampling", Image).NEAREST)
                tile.paste(snippet,((340-snippet.width)//2,27))
                draw = ImageDraw.Draw(tile)
                draw.text((6,6), f"{name} / {side}   {title}",fill="white")
                draw.text((6,244), f"{missing.sum()} observed pixels beyond tolerance",fill="#ffb28c")
                row.append(tile)
            strips.append(row)
    width, height = strips[0][0].size
    canvas=Image.new("RGB",(len(titles)*width,len(strips)*height+26),"#1d2831")
    for j,row in enumerate(strips):
        for i,tile in enumerate(row):
            canvas.paste(tile,(i*width,j*height))
    ImageDraw.Draw(canvas).text((6,len(strips)*height+6),
        "Green: observed mask   Blue: projected mesh   Orange: unexplained pixels   Yellow/purple: paired ends; line to nearest visible surface of that end",fill="white")
    canvas.save(path)
