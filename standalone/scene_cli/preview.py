"""Desktop preview of the three RCAM streams. Only the subsequent acquisition writes files."""
from contextlib import contextmanager, suppress
import socket
from threading import Event, Lock, Thread
import time

import cv2

from wrist_reconstruction.capture import CAMERAS
from .receiver import pending_roles, read_frame

LABELS = {"left_wrist": "Left wrist", "right_wrist": "Right wrist", "head": "Head"}


@contextmanager
def preview_streams(rig):
    """Keep only the latest decoded packet per camera while the operator arranges the scene."""
    cameras, limits = rig["cameras"], rig["capture"]
    timeout = limits["startup_timeout_s"]
    stop, lock = Event(), Lock()
    sockets, latest, errors = {}, {}, []

    def stream(role):
        endpoint = cameras["host"], cameras["ports"][role]
        try:
            with socket.create_connection(endpoint, timeout) as sock:
                with lock:
                    if stop.is_set():
                        return
                    sockets[role] = sock
                previous = None
                while not stop.is_set():
                    previous = read_frame(sock, role, cameras["streams"][role],
                                          time.monotonic() + timeout, previous)
                    with lock:
                        latest[role] = previous
        except Exception as exc:
            with lock:
                errors.append((role, exc))

    def snapshot():
        with lock:
            if errors:
                role, exc = errors[0]
                raise ConnectionError(f"{LABELS[role]} preview failed. Check its publisher. {exc}") from exc
            return latest.copy()

    threads = {role: Thread(target=stream, args=(role,), daemon=True, name=f"preview-{role}")
               for role in CAMERAS}
    for thread in threads.values():
        thread.start()
    try:
        yield snapshot
    finally:
        stop.set()
        with lock:
            opened = sockets.copy()
        for sock in opened.values():
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        # A cancelled connection attempt can still be waiting on its own network timeout.
        # Only connected workers own a stream that must be released before capture.
        for role in opened:
            threads[role].join()


def confirm_capture(rig):
    """Wait for an explicit decision. Fail closed if no desktop is available."""
    try:
        import tkinter as tk
        from PIL import Image, ImageTk
    except ImportError as exc:
        raise RuntimeError("The live preview needs python3-tk and Pillow. Use --no-preview for immediate capture.") from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("Cannot open a preview window. Use a desktop or --no-preview for immediate capture.") from exc

    try:
        with preview_streams(rig) as snapshot:
            return _show(root, tk, Image, ImageTk, snapshot, rig["capture"])
    finally:
        root.destroy()


def _show(root, tk, Image, ImageTk, snapshot, limits):
    background, panel, text = "#101820", "#1d2b37", "#f0f5f7"
    accent, muted = "#65e2bd", "#afc3cf"
    root.title("Scene reconstruction  |  Camera preview")
    root.configure(bg=background, padx=16, pady=14)
    width = min(3 * 640 + 24, int(root.winfo_screenwidth() * 0.94) - 32)
    height = min(480, (width - 24) // 4)
    root.geometry(f"{width + 32}x{height + 182}")
    root.minsize(720, 340)
    root.rowconfigure(1, weight=1)
    root.columnconfigure(0, weight=1)

    def label(parent, title, size=11, color=text, bg=background):
        return tk.Label(parent, text=title, font=("Sans", size, "bold"), anchor="w", bg=bg, fg=color)

    label(root, "Arrange the objects, then keep the scene still", 15).grid(row=0, sticky="w", pady=(0, 14))
    row = tk.Frame(root, bg=background)
    row.grid(row=1, sticky="nsew")
    row.rowconfigure(1, weight=1)
    images, headers = {}, {}
    for i, role in enumerate(CAMERAS):
        row.columnconfigure(i, weight=1, uniform="views")
        pad = (0 if i == 0 else 6, 0 if i == len(CAMERAS) - 1 else 6)
        headers[role] = label(row, LABELS[role], bg=panel)
        headers[role].grid(row=0, column=i, padx=pad, sticky="ew", ipady=6, ipadx=9)
        images[role] = tk.Canvas(row, width=1, height=1, highlightthickness=0, bg="#080e13")
        images[role].grid(row=1, column=i, padx=pad, sticky="nsew")
        images[role].create_image(0, 0, tags="feed")

    tools = tk.Frame(root, bg=background)
    tools.grid(row=2, sticky="ew", pady=(15, 0))
    status = label(tools, "Connecting to cameras...", color=muted)
    status.pack(side="left")
    decision = None
    ready = False

    def cancel(event=None):
        nonlocal decision
        decision = False

    def confirm(event=None):
        nonlocal decision
        if decision is None and ready and not pending_roles(snapshot(), limits):
            decision = True

    def button(title, command, bg, fg):
        widget = tk.Button(tools, text=title, command=command, font=("Sans", 11, "bold"), relief="flat",
                           padx=16, pady=8, fg=fg, bg=bg, activebackground=muted, activeforeground=background)
        widget.pack(side="right", padx=(10, 0))
        return widget

    capture = button("Capture   Enter", confirm, accent, background)
    capture.configure(state="disabled")
    button("Cancel   Esc", cancel, panel, text)
    root.protocol("WM_DELETE_WINDOW", cancel)
    for key in ("<Escape>", "q", "Q"):
        root.bind(key, cancel)
    for key in ("<Return>", "<KP_Enter>"):
        root.bind(key, confirm)

    rendered = {}
    while decision is None:
        root.update()
        if decision is not None:
            break
        frames = snapshot()
        pending = pending_roles(frames, limits)
        ready = not pending
        status.configure(text="All three cameras ready" if ready else "Waiting for fresh RGB-D",
                         fg=accent if ready else muted)
        capture.configure(state="normal" if ready else "disabled")
        for role, canvas in images.items():
            frame = frames.get(role)
            fresh = frame and time.monotonic() - frame["received"] <= limits["max_age_s"]
            state = "Live" if fresh else ("Stale" if frame else "Connecting")
            headers[role].configure(text=f"  {LABELS[role]}    /    {state}", fg=text if fresh else muted)
            if not frame:
                continue
            w, h = canvas.winfo_width(), canvas.winfo_height()
            key = frame["sequence"], w, h
            if key == rendered.get(role):
                continue
            rendered[role] = key
            color = frame["color"]
            scale = min(w / color.shape[1], h / color.shape[0])
            size = max(1, round(color.shape[1] * scale)), max(1, round(color.shape[0] * scale))
            rgb = cv2.cvtColor(cv2.resize(color, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            canvas.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=root)
            canvas.coords("feed", w // 2, h // 2)
            canvas.itemconfigure("feed", image=canvas.photo)
        root.after(25)
    return decision
