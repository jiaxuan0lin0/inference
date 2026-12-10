"""Review grasp candidates in a live MuJoCo desktop workbench."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import time
import tkinter as tk
from tkinter import messagebox, ttk

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageTk
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from inference.grasp_preview import GraspOverlay, GraspTargets, pose_vector
from inference.grasp_target.candidates import COUNT
from inference.mujoco_sim import FR3_XML, ROOT, build_scene, load_pose
from inference.perception.mujoco_camera import RGBD_CAMERA, ColorIntrinsics
from inference.zmq_io import protocol as p
from inference.zmq_io.run_grasp import PolicyClient, run_reviewed_grasp

SETTINGS = ROOT / "inference/robot_settings.yaml"
BG = "#edf1f5"
PANEL = "#ffffff"
INK = "#15283b"
MUTED = "#496277"
VIEW = "#101b27"
BORDER = "#d6e0e9"
RENDER_SIZE = (1000, 700)
STATUS_INTERVAL = 0.10
RGB_STALE_S = 0.50


class Workbench:
    def __init__(self, root, renderer, model, data, joints, targets, pose, *, count, lift,
                 robot_client=None, session=None, check_processes=None, newest_frame=None, first_frame=None):
        self.root, self.renderer, self.model, self.data = root, renderer, model, data
        self.targets, self.lift = targets, lift
        self.robot_client, self.session, self.check_processes = robot_client, session, check_processes
        self.newest_frame, self.rgb = newest_frame, first_frame
        self.rgb_layout = None
        self.joints, self.joint_stamp = joints, None
        self.messages = SimpleQueue()
        self.jobs = set()
        self.robot_status = {}
        self.robot_notice = ""
        self.cancel_requested = False
        self.next_status = 0.0
        self.status_generation = 0
        self.last_result = None
        self.known_robot_run = False
        self.robot_request_uncertain = False
        self.pose = None if pose is None else pose.copy()
        self.displayed = None
        self.selected = 0
        self.rows = []
        self.count = tk.StringVar(value=str(count))
        self.show_markers = tk.BooleanVar(value=True)
        self.camera = mujoco.MjvCamera()
        self.fixed_camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, RGBD_CAMERA)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:5] = 0
        self.object_q = model.joint("object_free").qposadr.item()
        model.geom_group[model.geom("tracked_object").id] = 5
        self.overlay = GraspOverlay(model, joints[p.ARM_JOINTS:])
        self.close_view = False
        self.drag_position = None
        self.build()
        self.populate()
        self.set_view(False)
        if self.fixed_camera >= 0:
            self.l515_view()

    def build(self):
        root = self.root
        title = "Grasp Digital Twin" if self.newest_frame else "Grasp Workbench"
        root.title(title)
        root.geometry("1540x790" if self.newest_frame else "1310x822")
        root.minsize(1120 if self.newest_frame else 930, 650)
        root.configure(bg=BG)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TLabel", foreground=INK, background=PANEL, font=("DejaVu Sans", 10))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Section.TLabel", font=("DejaVu Sans", 12, "bold"))
        style.configure("TButton", padding=(10, 8), background="#eaf0f5", foreground=INK,
                        font=("DejaVu Sans", 10, "bold"))
        style.configure("Execute.TButton", background="#9b4524", foreground="white")
        style.map("Execute.TButton", background=[("disabled", "#e9e4e1"), ("active", "#ae512b")],
                  foreground=[("disabled", "#736762")])
        style.configure("TCheckbutton", background=PANEL, foreground=INK, font=("DejaVu Sans", 10))
        style.configure("Treeview", rowheight=30, font=("DejaVu Sans", 10), fieldbackground=PANEL,
                        background=PANEL, foreground=INK, borderwidth=0)
        style.configure("Treeview.Heading", background="#eaf0f5", foreground=INK,
                        font=("DejaVu Sans", 9, "bold"))
        style.map("Treeview", background=[("selected", "#ccebe4")], foreground=[("selected", INK)])

        top = tk.Frame(root, bg=VIEW, padx=24, pady=15)
        top.grid(row=0, column=0, sticky="ew")
        tk.Label(top, text=title, bg=VIEW, fg="white",
                 font=("DejaVu Sans", 20, "bold")).pack(side="left")
        tk.Label(top, text="FR3 / Sharpa Wave", bg=VIEW, fg="#adc2d7",
                 font=("DejaVu Sans", 11)).pack(side="left", padx=18)
        tk.Label(top, text="ROBOT SESSION" if self.session else "PREVIEW",
                 bg="#254051", fg="#b3f1df", padx=10, pady=5,
                 font=("DejaVu Sans", 9, "bold")).pack(side="right")

        content = tk.Frame(root, bg=BG, padx=16, pady=16)
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        panes = tk.Frame(content, bg=BG)
        panes.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        panes.rowconfigure(0, weight=1)
        panes.columnconfigure(0, weight=1, uniform="video")
        if self.newest_frame:
            panes.columnconfigure(1, weight=1, uniform="video")
            rgb_viewport = tk.Frame(panes, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
            rgb_viewport.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
            rgb_toolbar = tk.Frame(rgb_viewport, bg=PANEL, padx=12, height=48)
            rgb_toolbar.pack(fill="x")
            rgb_toolbar.pack_propagate(False)
            ttk.Label(rgb_toolbar, text="L515 RGB", style="Section.TLabel").pack(side="left")
            self.rgb_canvas = tk.Canvas(rgb_viewport, bg=VIEW, highlightthickness=0)
            self.rgb_canvas.pack(fill="both", expand=True)
            self.rgb_image = self.rgb_canvas.create_image(0, 0)
            self.rgb_label = ttk.Label(rgb_viewport, style="Muted.TLabel", padding=(12, 9))
            self.rgb_label.pack(fill="x")
        viewport = tk.Frame(panes, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        viewport.grid(row=0, column=int(bool(self.newest_frame)), sticky="nsew")
        toolbar = tk.Frame(viewport, bg=PANEL, padx=12, pady=9)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="MuJoCo", style="Section.TLabel").pack(side="left")
        ttk.Button(toolbar, text="Orbit" if self.newest_frame else "Workbench",
                   command=lambda: self.set_view(False)).pack(side="right")
        ttk.Button(toolbar, text="Close-up" if self.newest_frame else "Grasp close-up",
                   command=lambda: self.set_view(True)).pack(side="right", padx=5)
        if self.fixed_camera >= 0:
            ttk.Button(toolbar, text="L515 view", command=self.l515_view).pack(side="right")
        self.canvas = tk.Canvas(viewport, bg=VIEW, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.image_id = self.canvas.create_image(0, 0)
        self.canvas.bind("<ButtonPress-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.orbit)
        self.canvas.bind("<Button-4>", lambda event: self.zoom(0.88))
        self.canvas.bind("<Button-5>", lambda event: self.zoom(1.13))
        self.canvas.bind("<MouseWheel>", lambda event: self.zoom(0.88 if event.delta > 0 else 1.13))
        footer = tk.Frame(viewport, bg=PANEL, padx=12, pady=9)
        footer.pack(fill="x")
        if self.newest_frame:
            self.twin_label = ttk.Label(footer, style="Muted.TLabel")
            self.twin_label.pack(side="left")
        else:
            ttk.Label(footer, text="Turquoise hand · Selected grasp", style="Muted.TLabel").pack(side="left")
            ttk.Label(footer, text="Drag to orbit · Scroll to zoom", style="Muted.TLabel").pack(side="right")

        side = tk.Frame(content, bg=PANEL, padx=15, pady=14, highlightbackground=BORDER, highlightthickness=1)
        side.grid(row=0, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1, minsize=284)
        side.rowconfigure(3, weight=1)
        ttk.Label(side, text="Grasp candidates", style="Section.TLabel").grid(sticky="w")
        ttk.Label(side, text=self.targets.mesh.name, style="Muted.TLabel", wraplength=280).grid(sticky="w", pady=(4, 12))

        count_bar = tk.Frame(side, bg=PANEL)
        count_bar.grid(sticky="ew", pady=(0, 8))
        ttk.Label(count_bar, text="Grasps to show").pack(side="left")
        self.count_box = ttk.Spinbox(count_bar, from_=1, to=len(self.targets.templates), width=5,
                                    textvariable=self.count, command=self.populate)
        self.count_box.pack(side="left", padx=(9, 5))
        self.count_box.bind("<Return>", self.populate)
        self.count_box.bind("<FocusOut>", self.populate)
        ttk.Label(count_bar, text=f"/ {len(self.targets.templates)}", style="Muted.TLabel").pack(side="left")

        table = tk.Frame(side, bg=PANEL)
        table.grid(sticky="nsew")
        self.table = ttk.Treeview(table, columns=("number", "template"), show="headings", selectmode="browse", height=6)
        self.table.heading("number", text="Grasp")
        self.table.heading("template", text="Template")
        self.table.column("number", width=62, minwidth=62, stretch=False, anchor="center")
        self.table.column("template", width=202)
        self.table.bind("<<TreeviewSelect>>", self.select_grasp)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        ttk.Checkbutton(side, text="Show candidate markers", variable=self.show_markers).grid(sticky="w", pady=(7, 12))
        ttk.Separator(side).grid(sticky="ew", pady=(0, 11))

        ttk.Label(side, text="Physical robot", style="Section.TLabel").grid(sticky="w")
        self.robot_label = ttk.Label(side, style="Muted.TLabel", wraplength=280)
        self.robot_label.grid(sticky="w", pady=(4, 9))
        self.execute = ttk.Button(side, text="Execute on robot", style="Execute.TButton", command=self.execute_grasp)
        self.execute.grid(sticky="ew")
        if self.session:
            self.cancel = ttk.Button(side, text="Cancel robot grasp", command=self.request_cancel)
            self.cancel.grid(sticky="ew", pady=(5, 0))
        self.update_controls()

    def populate(self, _event=None):
        if self.robot_busy():
            return
        try:
            count = max(1, min(len(self.targets.templates), int(self.count.get())))
        except ValueError:
            count = len(self.rows) or 1
        self.count.set(str(count))
        if len(self.rows) == count:
            return
        self.rows = self.targets.select(count)
        self.selected = min(self.selected, count - 1)
        self.table.delete(*self.table.get_children())
        for number, row in enumerate(self.rows):
            self.table.insert("", "end", iid=str(number), values=(number, self.targets.templates[row]))
        self.table.selection_set(str(self.selected))
        self.table.see(str(self.selected))

    def select_grasp(self, _event):
        selected = self.table.selection()
        if not selected or int(selected[0]) == self.selected:
            return
        if self.robot_busy():
            self.table.selection_set(str(self.selected))
            return
        self.selected = int(selected[0])

    def set_view(self, close):
        self.close_view = close
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = self.pose[:3] if close and self.pose is not None else [0.32, 0.0, 0.27]
        self.camera.distance = max(0.32, self.targets.length * 4.5) if close else 1.45
        self.camera.azimuth = 128
        self.camera.elevation = -27

    def l515_view(self):
        self.close_view = False
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = self.fixed_camera

    def drag_start(self, event):
        self.drag_position = event.x, event.y

    def orbit(self, event):
        if self.camera.type == mujoco.mjtCamera.mjCAMERA_FIXED:
            return
        x, y = self.drag_position or (event.x, event.y)
        self.camera.azimuth -= (event.x - x) * 0.38
        self.camera.elevation = np.clip(self.camera.elevation - (event.y - y) * 0.38, -89, 89)
        self.drag_position = event.x, event.y

    def zoom(self, scale):
        if self.camera.type != mujoco.mjtCamera.mjCAMERA_FIXED:
            self.camera.distance = np.clip(self.camera.distance * scale, 0.09, 4.0)

    def background(self, name, action):
        self.jobs.add(name)

        def call():
            try:
                self.messages.put((name, action(), None))
            except Exception as error:
                self.messages.put((name, None, error))

        Thread(target=call, daemon=True, name=f"grasp-{name}").start()

    def status_pose(self):
        pose = self.robot_status.get("object_pose")
        if self.robot_status.get("preview_session") == self.session and pose is not None:
            return p.ObjectPose.decode(pose).pose
        return None

    def robot_busy(self):
        return ("execute" in self.jobs or "cancel" in self.jobs or self.known_robot_run or self.robot_request_uncertain
                or bool(self.robot_status.get("running")))

    def can_execute(self):
        if (not self.session or self.displayed is None or self.robot_busy()
                or not self.robot_status.get("hardware_enabled") or not self.twin_pose_current()):
            return False
        preview_pose, row = self.displayed
        live_pose = self.status_pose()
        return row == self.rows[self.selected] and live_pose is not None and not p.pose_moved(preview_pose, live_pose)

    def execute_grasp(self):
        if not self.can_execute():
            return
        preview_pose, row = self.displayed
        label = self.selected
        if not messagebox.askyesno("Execute on robot",
                                   f"Send grasp {label} · {self.targets.templates[row]} to the physical robot?",
                                   parent=self.root, default="no"):
            return
        task = {"mesh_path": str(self.targets.mesh), **self.targets.task(row)}
        client = PolicyClient(self.robot_client.host, self.robot_client.port)
        self.robot_notice = f"Sending grasp {label}…"
        self.status_generation += 1
        self.background("execute", lambda: run_reviewed_grasp(
            client, task, self.lift, preview_pose, self.session))

    def request_cancel(self):
        self.cancel_requested = True
        self.robot_notice = "Cancellation requested"

    def handle_status(self, status):
        matched = status.get("preview_session") == self.session
        self.robot_status = status if matched else {}
        if not matched:
            return
        if self.newest_frame is None:
            pose = self.status_pose()
            if pose is not None:
                self.pose = pose
        joints = status.get("robot_state")
        if joints is not None:
            arm = p.vector(joints, "arm_q", p.ARM_JOINTS)
            hand = p.vector(joints, "hand_q", p.HAND_JOINTS)
            self.data.qpos[self.joints] = np.r_[arm, hand]
            self.joint_stamp = p.number(joints, "stamp")
        if "execute" in self.jobs:
            return
        self.robot_request_uncertain = False
        result = status.get("last_result")
        if status.get("running"):
            self.known_robot_run = True
        elif self.known_robot_run or (result is not None and result != self.last_result):
            self.known_robot_run = False
            self.cancel_requested = False
            if result:
                reason = str(result.get("end_reason") or "finished").replace("_", " ")
                error = result.get("error")
                self.robot_notice = f"Robot episode ended · {reason}" + (f" ({error})" if error else "")
        elif self.cancel_requested:
            self.cancel_requested = False
        self.last_result = result

    def collect_messages(self):
        while True:
            try:
                name, result, error = self.messages.get_nowait()
            except Empty:
                return
            self.jobs.remove(name)
            if name == "status":
                if error:
                    self.robot_status = {}
                    self.status_error = str(error)
                else:
                    self.status_error = None
                    generation, status = result
                    if generation == self.status_generation:
                        self.handle_status(status)
            elif name == "execute":
                if error or not result["ok"]:
                    self.robot_notice = str(error) if error else result["error"]
                    self.robot_request_uncertain = isinstance(error, TimeoutError)
                    if not self.robot_request_uncertain:
                        self.cancel_requested = False
                else:
                    self.known_robot_run = True
                    self.robot_notice = "Robot episode started"
                self.next_status = 0.0
            elif name == "cancel":
                self.cancel_requested = False
                self.robot_notice = f"Cancellation failed · {error}" if error else "Cancellation sent"
                self.next_status = 0.0

    def update_controls(self):
        self.count_box.configure(state="disabled" if self.robot_busy() else "normal")
        self.execute.configure(state="normal" if self.can_execute() else "disabled")
        if not self.session:
            status = "Open a live robot session to execute"
        elif self.robot_busy():
            status = self.robot_notice or "Robot grasp in progress"
        elif not self.robot_status:
            status = getattr(self, "status_error", None) or "Waiting for the live session"
        elif self.status_pose() is None or not self.twin_pose_current():
            status = "Waiting for a fresh tracked object pose"
        elif not self.robot_status.get("hardware_enabled"):
            status = "Waiting for the FR3 and Sharpa bridge"
        else:
            status = self.robot_notice or "Live tracking and robot state ready"
        self.robot_label.configure(text=status[:330])
        if self.session:
            cancelable = self.robot_busy() and not self.cancel_requested and "cancel" not in self.jobs
            self.cancel.configure(state="normal" if cancelable else "disabled")

    def rgb_current(self):
        return self.rgb is not None and time.time() - self.rgb.stamp <= RGB_STALE_S

    def twin_pose_current(self):
        return self.newest_frame is None or (self.rgb_current() and self.rgb.object_pose is not None)

    def draw_rgb(self):
        frame = self.newest_frame()
        if frame is not None:
            self.rgb = frame
            if frame.object_pose is not None:
                self.pose = frame.object_pose
        if self.rgb is None:
            self.rgb_label.configure(text="Waiting for L515 RGB")
            return
        size = self.rgb_canvas.winfo_width(), self.rgb_canvas.winfo_height()
        layout = (self.rgb.stamp, *size)
        if min(size) > 1 and layout != self.rgb_layout:
            self.rgb_layout = layout
            self.rgb_photo = self.show_image(self.rgb.image.copy(), self.rgb_canvas, self.rgb_image)
        self.rgb_label.configure(text="Live RGB" if self.rgb_current() else "Last RGB frame · Stream interrupted")
        if self.twin_pose_current():
            pose_status = "Live object pose"
        elif self.pose is not None:
            pose_status = "Last tracked pose"
        else:
            pose_status = "Select the object in FoundationPose"
        if self.joint_stamp is not None and time.time() - self.joint_stamp <= 0.25:
            joint_status = "Live joints"
        elif self.joint_stamp is not None:
            joint_status = "Last joints"
        else:
            joint_status = "Home pose"
        self.twin_label.configure(text=f"{pose_status} · {joint_status}")

    def show_image(self, picture, canvas, image_id):
        width, height = canvas.winfo_width(), canvas.winfo_height()
        picture.thumbnail((width, height), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(picture, master=self.root)
        canvas.coords(image_id, width / 2, height / 2)
        canvas.itemconfigure(image_id, image=photo)
        return photo

    def draw(self):
        pose = self.pose
        self.options.geomgroup[5] = int(pose is not None)
        if pose is not None:
            self.data.qpos[self.object_q:self.object_q + 7] = pose[[0, 1, 2, 6, 3, 4, 5]]
            if self.close_view:
                self.camera.lookat[:] = pose[:3]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        if pose is not None:
            self.overlay.draw(self.renderer.scene, self.targets, self.rows, self.selected, pose, self.show_markers.get())
            self.displayed = pose, self.rows[self.selected]
        self.photo = self.show_image(Image.fromarray(self.renderer.render()), self.canvas, self.image_id)

    def pulse(self):
        start = time.monotonic()
        self.collect_messages()
        if self.session and not {"status", "execute"} & self.jobs and start >= self.next_status:
            self.next_status = start + STATUS_INTERVAL
            generation = self.status_generation

            def status():
                if self.check_processes is not None:
                    self.check_processes()
                return generation, self.robot_client.status()

            self.background("status", status)
        if self.cancel_requested and self.robot_status.get("running") and "cancel" not in self.jobs:
            self.background("cancel", self.robot_client.cancel)
        if self.newest_frame:
            self.draw_rgb()
        if self.canvas.winfo_width() > 1:
            self.draw()
        self.update_controls()
        delay = max(1, round(1000 * (1 / 30 - (time.monotonic() - start))))
        self.root.after(delay, self.pulse)


def launch(targets_path: Path, pose: np.ndarray | None, *, count: int, lift_height_m: float = 0.30,
           robot_client: PolicyClient | None = None,
           session: str | None = None, check_processes=None,
           newest_frame=None, first_frame=None, camera_transform: np.ndarray | None = None) -> None:
    targets = GraspTargets(targets_path)
    settings = yaml.safe_load(SETTINGS.read_text())
    low, high = settings["common"]["lift"]["target_height_above_base_range_m"]
    if not low <= lift_height_m <= high:
        raise ValueError(f"Lift height must be between {low:g} and {high:g} m")
    if count <= 0:
        raise ValueError("Candidate count must be positive")
    mesh = trimesh.load(targets.mesh, force="mesh", process=False)
    transform = np.eye(4)
    if pose is not None:
        transform[:3, 3] = pose[:3]
        transform[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    render_size, camera_kwargs = RENDER_SIZE, {}
    if first_frame is not None:
        render_size = first_frame.image.size
        camera_kwargs = {"camera_transform": camera_transform,
                         "camera_intrinsics": ColorIntrinsics(*render_size, *first_frame.intrinsics)}
    model, data, q, _, _ = build_scene(FR3_XML, mesh, transform, 1.0, settings, **camera_kwargs)
    model.vis.global_.offwidth, model.vis.global_.offheight = render_size
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError(f"Could not open the workbench window ({error})") from error
    try:
        with mujoco.Renderer(model, width=render_size[0], height=render_size[1],
                             max_geom=model.ngeom + len(targets.templates) + 64) as renderer:
            app = Workbench(root, renderer, model, data, q, targets, pose,
                            count=min(count, len(targets.templates)), lift=lift_height_m,
                            robot_client=robot_client, session=session, check_processes=check_processes,
                            newest_frame=newest_frame, first_frame=first_frame)
            root.after(1, app.pulse)
            root.mainloop()
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True, help="existing targets.npz and its object mesh")
    parser.add_argument("--pose", type=Path, help="object pose JSON, defaults to object_pose.json beside targets or mesh")
    parser.add_argument("--calibration", type=Path,
                        help="calibration for an optical-frame pose (default: inference/l515_camera.yaml)")
    parser.add_argument("--count", type=int, default=COUNT)
    args = parser.parse_args()
    try:
        pose_path = args.pose or args.targets.parent / "object_pose.json"
        if args.pose is None and not pose_path.is_file():
            with np.load(args.targets) as rows:
                pose_path = Path(str(rows["mesh_path"])).parent / "object_pose.json"
        pose = pose_vector(load_pose(pose_path, args.calibration))
        launch(args.targets, pose, count=args.count)
    except (OSError, ValueError, KeyError, RuntimeError, tk.TclError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
