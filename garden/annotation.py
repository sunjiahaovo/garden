"""Manual boxes use exactly the same image preprocessing as inference."""
import json
from pathlib import Path
import gradio as gr
from PIL import Image, ImageDraw

from .config import image_files, external_path
from .runtime.io_utils import load_images


def launch(images_dir, output_path, port):
    output = external_path(output_path, "annotation output")
    if output.exists():
        raise ValueError(f"Annotation output already exists: {output}")
    paths = image_files(images_dir)
    images = load_images([str(p) for p in paths])
    def select_frame(index):
        return images[int(index)], [], "Click two opposite corners, then add the object."
    def click(index, corners, event: gr.SelectData):
        points = (corners + [list(event.index)])[-2:]
        preview = Image.fromarray(images[int(index)]).copy()
        draw = ImageDraw.Draw(preview)
        for x, y in points:
            draw.ellipse((x-3, y-3, x+3, y+3), fill="red")
        if len(points) == 2:
            x1, x2 = sorted(p[0] for p in points)
            y1, y2 = sorted(p[1] for p in points)
            draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
        return preview, points
    def add(index, corners, name, objects):
        if len(corners) != 2:
            raise gr.Error("Select two corners first.")
        x1, x2 = sorted(p[0] for p in corners)
        y1, y2 = sorted(p[1] for p in corners)
        if x1 == x2 or y1 == y2:
            raise gr.Error("The box must have positive width and height.")
        items = objects + [dict(object_id=len(objects), name=name.strip() or f"obj_{len(objects):03d}", selected_index=int(index), bbox_xyxy=[x1, y1, x2, y2])]
        return items, items, [], images[int(index)]
    def save(objects):
        if not objects:
            raise gr.Error("Add at least one object.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(objects, stream, indent=2)
        return f"Saved {len(objects)} objects to {output}"
    with gr.Blocks(title="GARDEN object selection") as app:
        gr.Markdown("# GARDEN\nSelect a view, click two box corners, and add each object. Save the boxes to use with inference.")
        corners, objects = gr.State([]), gr.State([])
        index = gr.Dropdown(choices=[(f"{i}: {p.name}", i) for i, p in enumerate(paths)], value=0, label="View")
        image = gr.Image(value=images[0], interactive=False, label="Click two opposite corners")
        name = gr.Textbox(label="Object name")
        add_button = gr.Button("Add object")
        listing = gr.JSON(value=[], label="Objects")
        save_button = gr.Button("Save objects JSON")
        status = gr.Textbox(value="Click two opposite corners, then add the object.", interactive=False)
        index.change(select_frame, [index], [image, corners, status])
        image.select(click, [index, corners], [image, corners])
        add_button.click(add, [index, corners, name, objects], [objects, listing, corners, image])
        save_button.click(save, [objects], [status])
    app.launch(server_name="127.0.0.1", server_port=port, share=False)
