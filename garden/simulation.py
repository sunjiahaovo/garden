import os
import time
from pathlib import Path
import numpy as np
import torch
import trimesh
from PIL import Image
def _fmt_vec(vec):
    """Format vector as space-separated string."""
    return " ".join(f"{v:.6f}" for v in vec)

def _rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    r = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat) + 1e-12
    return quat.astype(np.float32)

def _build_side_by_side_image(left_img: Image.Image, right_img: Image.Image) -> Image.Image:
    left = left_img.convert("RGB")
    right = right_img.convert("RGB")
    target_h = min(left.height, right.height)
    if left.height != target_h:
        left = left.resize((int(round(left.width * (target_h / max(left.height, 1)))), target_h), Image.BILINEAR)
    if right.height != target_h:
        right = right.resize((int(round(right.width * (target_h / max(right.height, 1)))), target_h), Image.BILINEAR)

    gap = 8
    canvas = Image.new("RGB", (left.width + gap + right.width, target_h), color=(25, 25, 25))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    return canvas

def _make_compare_grid(compare_paths: list[str], out_path: str, columns: int = 4):
    if not compare_paths:
        return
    images = []
    for path in compare_paths:
        if os.path.exists(path):
            images.append(Image.open(path).convert("RGB"))
    if not images:
        return

    tile_w = max(im.width for im in images)
    tile_h = max(im.height for im in images)
    columns = max(1, int(columns))
    rows = int(np.ceil(len(images) / columns))
    grid = Image.new("RGB", (columns * tile_w, rows * tile_h), color=(15, 15, 15))

    for idx, im in enumerate(images):
        col = idx % columns
        row = idx // columns
        x = col * tile_w
        y = row * tile_h
        if im.size != (tile_w, tile_h):
            im = im.resize((tile_w, tile_h), Image.BILINEAR)
        grid.paste(im, (x, y))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    grid.save(out_path)

def _build_mujoco_xml(
    mesh_entries: str,
    body_entries: str,
    timestep: float = 0.001,  # Smaller timestep for stability with high friction
    density: float = 1000.0,
    friction: tuple = (2.0, 0.5, 0.0001),
    gravity: tuple = (0.0, 9.81, 0.0),  # GV coordinate: +y is down
    solver_iterations: int = 50,  # More iterations for contact stability
) -> str:
    """Build MuJoCo XML scene description.
    
    Note on friction parameter:
    - friction[0]: sliding friction (tangent), typical range 0.5-2.0
    - friction[1]: torsional friction, typical range 0.001-0.01
    - friction[2]: rolling friction, typical range 0.0001-0.001
    
    High friction values (>5) may cause numerical instability and penetration.
    If objects slide too much, try increasing friction[0] gradually (max ~3-5),
    or reduce timestep for better stability.
    """
    return f"""
<mujoco model="scene_simulation">
  <compiler angle="radian" coordinate="local" meshdir="."/>
  <option gravity="{_fmt_vec(gravity)}" timestep="{timestep:.6f}" iterations="{solver_iterations}" solver="Newton" cone="pyramidal" impratio="100"/>
  <size njmax="20000" nconmax="4000"/>
  <default>
    <geom density="{density:.6f}" friction="{_fmt_vec(friction)}"/>
  </default>
  <asset>
{mesh_entries}
  </asset>
  <worldbody>
    <light name="key" pos="1 1 2" dir="-1 -1 -2"/>
{body_entries}
  </worldbody>
</mujoco>
""".strip()

def load_scene_data(scene_data_path: str) -> dict:
    """Load scene data from .pt file."""
    print(f"Loading scene data from: {scene_data_path}")
    data = torch.load(scene_data_path, map_location="cpu", weights_only=False)
    
    # Validate required fields
    required_fields = ["point_cloud"]
    for field in required_fields:
        if field not in data:
            raise ValueError(f"Missing required field: {field}")
    
    # Print info
    pc = data["point_cloud"]
    obj_list = data.get("object_meshes")
    if obj_list is None:
        obj_single = data.get("object_mesh")
        if obj_single is None:
            raise ValueError("Missing object_mesh or object_meshes")
        obj_list = [obj_single]
    data["object_meshes"] = obj_list
    print(f"  Point cloud: {pc['points'].shape[0]} points")
    print(f"  Object meshes: {len(obj_list)}")
    for i, obj in enumerate(obj_list):
        print(f"    Object {i}: {obj['vertices'].shape[0]} vertices, {obj['faces'].shape[0]} faces")
    
    floor_meshes = data.get("floor_meshes", None)
    gs_splats = data.get("gaussian_splats", None)
    if floor_meshes:
        print(f"  Floor meshes: {len(floor_meshes)} mesh(es)")
    else:
        print("  Warning: No floor mesh found - object may fall infinitely!")
    
    if gs_splats:
        print(f"  Gaussian splats: {gs_splats['centers'].shape[0]} gaussians")
    
    return data

def _normalize_vertex_colors(colors):
    if colors is None:
        return None
    colors = np.asarray(colors)
    if colors.size == 0:
        return None
    if colors.dtype != np.uint8:
        max_val = float(colors.max()) if colors.size else 1.0
        if max_val <= 1.0:
            colors = (np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            colors = np.clip(colors, 0.0, 255.0).astype(np.uint8)
    return colors

def prepare_simulation_files(
    scene_data: dict,
    output_dir: Path,
    object_z_offset: float = 0.05,
    object_spacing: float = 0.2,
) -> tuple:
    """
    Prepare mesh files and MuJoCo XML for simulation.
    
    Args:
        scene_data: Loaded scene data dict
        output_dir: Directory to save mesh files and XML
        object_z_offset: Initial height offset for object (to let it drop)
    
    Returns:
        (xml_path, object_meshes, floor_meshes)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    mesh_entries = []
    body_entries = []
    
    # 1. Process floor meshes (static collision bodies)
    floor_meshes = scene_data.get("floor_meshes", None)
    if floor_meshes:
        for idx, floor_data in enumerate(floor_meshes):
            vertices = floor_data["vertices"]
            faces = floor_data["faces"]
            
            floor_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            
            # DEBUG: Print floor normal and angle with Y axis
            # Get face normals
            # face_normals = floor_mesh.face_normals  # (F, 3)
            # avg_normal = face_normals.mean(axis=0)
            # avg_normal = avg_normal / (np.linalg.norm(avg_normal) + 1e-8)  # normalize
            # # Y axis vector
            # y_axis = np.array([0.0, 1.0, 0.0])
            # Angle between average normal and Y axis
            # cos_angle = np.clip(np.dot(avg_normal, y_axis), -1.0, 1.0)
            # angle_rad = np.arccos(cos_angle)
            # angle_deg = np.degrees(angle_rad)
            # print(f"[DEBUG] Floor {idx} - Face normals (all faces):")
            # for fi, fn in enumerate(face_normals):
            #     print(f"  Face {fi}: normal = [{fn[0]:.6f}, {fn[1]:.6f}, {fn[2]:.6f}]")
            # print(f"[DEBUG] Floor {idx} - Average normal: [{avg_normal[0]:.6f}, {avg_normal[1]:.6f}, {avg_normal[2]:.6f}]")
            # print(f"[DEBUG] Floor {idx} - Angle with Y axis: {angle_deg:.4f}° (0° = parallel to Y, 90° = perpendicular to Y)")

            floor_name = f"floor_{idx}"
            floor_path = output_dir / f"{floor_name}.obj"
            floor_mesh.export(floor_path)
            
            mesh_entries.append(
                f'    <mesh name="{floor_name}" file="{floor_path.name}"/>'
            )
            body_entries.append(
                f'    <geom name="{floor_name}" type="mesh" mesh="{floor_name}" '
                f'rgba="0.5 0.5 0.5 1" contype="1" conaffinity="2"/>'
            )
    
    # 2. Process object meshes (dynamic rigid bodies)
    object_meshes = []
    for idx, obj_data in enumerate(scene_data.get("object_meshes", [])):
        obj_vertices = obj_data["vertices"]
        obj_faces = obj_data["faces"]

        object_mesh = trimesh.Trimesh(vertices=obj_vertices, faces=obj_faces, process=False)
        obj_colors = _normalize_vertex_colors(obj_data.get("vertex_colors", None))
        if obj_colors is not None and len(obj_colors) == len(object_mesh.vertices):
            if obj_colors.shape[1] == 3:
                alpha = np.full((len(obj_colors), 1), 255, dtype=np.uint8)
                obj_colors = np.concatenate([obj_colors, alpha], axis=1)
            else:
                obj_colors = obj_colors[:, :4]
            object_mesh.visual.vertex_colors = obj_colors

        flatten_threshold = 0.001  # 1cm threshold
        vertices = object_mesh.vertices.copy()
        vertical_coords = vertices[:, 1]  # Y axis
        bottom_level = np.max(vertical_coords)
        mask = vertical_coords > (bottom_level - flatten_threshold)
        n_flattened = np.sum(mask)
        print(f"[Preprocess] Obj {idx}: Flattening {n_flattened} vertices at bottom (Y >= {bottom_level - flatten_threshold:.4f})")
        vertices[mask, 1] = bottom_level

        object_mesh.vertices = vertices
        object_mesh.fix_normals()

        mesh_in_world = bool(obj_data.get("mesh_in_world", False))
        if mesh_in_world:
            init_pos = np.array([0.0, object_z_offset, 0.0])
        else:
            init_pos = np.array([idx * object_spacing, object_z_offset, 0.0])

        obj_name = f"object_{idx}"
        obj_path = output_dir / f"{obj_name}.obj"
        object_mesh.export(obj_path)

        mesh_entries.append(
            f'    <mesh name="{obj_name}" file="{obj_path.name}"/>'
        )
        body_entries.append(
            "\n".join([
                f'    <body name="{obj_name}" pos="{_fmt_vec(init_pos)}" quat="1 0 0 0">',
                '      <freejoint/>',
                f'      <geom type="mesh" mesh="{obj_name}" rgba="1.0 0.6 0.0 1" '
                f'contype="2" conaffinity="1" '
                f'condim="4"/>',
                '    </body>',
            ])
        )
        object_meshes.append(object_mesh)
    
    # 3. Build and save XML
    xml_content = _build_mujoco_xml(
        mesh_entries="\n".join(mesh_entries),
        body_entries="\n".join(body_entries),
    )
    xml_path = output_dir / "scene.xml"
    xml_path.write_text(xml_content)
    print(f"MuJoCo scene saved to: {xml_path}")
    
    return xml_path, object_meshes, floor_meshes

def _resolve_initial_penetration_mujoco(
    mujoco,
    model,
    data,
    object_count: int,
    max_iters: int = 60,
    penetration_tol: float = 1e-4,
    step_scale: float = 0.6,
    max_push_per_iter: float = 0.03,
) -> tuple[int, float]:
    dynamic_body_ids: list[int] = []
    body_qpos_adr: dict[int, int] = {}

    for idx in range(int(object_count)):
        body_name = f"object_{idx}"
        body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
        if body_id < 0:
            continue
        jnt_num = int(model.body_jntnum[body_id])
        if jnt_num <= 0:
            continue
        jnt_adr = int(model.body_jntadr[body_id])
        if int(model.jnt_type[jnt_adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        qpos_adr = int(model.jnt_qposadr[jnt_adr])
        dynamic_body_ids.append(body_id)
        body_qpos_adr[body_id] = qpos_adr

    if not dynamic_body_ids:
        return 0, 0.0

    dynamic_set = set(dynamic_body_ids)
    total_shift = 0.0
    last_max_depth = 0.0

    for it in range(int(max_iters)):
        mujoco.mj_forward(model, data)
        body_shift = {bid: np.zeros(3, dtype=np.float64) for bid in dynamic_body_ids}
        contact_count = 0
        max_depth = 0.0

        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            dist = float(c.dist)
            if dist >= -float(penetration_tol):
                continue

            geom1 = int(c.geom1)
            geom2 = int(c.geom2)
            body1 = int(model.geom_bodyid[geom1])
            body2 = int(model.geom_bodyid[geom2])
            b1_dyn = body1 in dynamic_set
            b2_dyn = body2 in dynamic_set
            if (not b1_dyn) and (not b2_dyn):
                continue

            normal = np.array(c.frame[:3], dtype=np.float64)
            nrm = float(np.linalg.norm(normal))
            if nrm < 1e-12:
                continue
            normal /= nrm

            depth = -dist
            max_depth = max(max_depth, depth)
            push = min(float(max_push_per_iter), float(step_scale) * (depth + float(penetration_tol)))
            if push <= 0:
                continue

            if b1_dyn and b2_dyn and body1 != body2:
                delta = 0.5 * push * normal
                body_shift[body1] -= delta
                body_shift[body2] += delta
            elif b1_dyn:
                body_shift[body1] -= push * normal
            elif b2_dyn:
                body_shift[body2] += push * normal

            contact_count += 1

        if contact_count == 0:
            return it, last_max_depth

        iter_shift = 0.0
        for bid, delta in body_shift.items():
            qadr = body_qpos_adr.get(bid)
            if qadr is None:
                continue
            data.qpos[qadr : qadr + 3] += delta.astype(data.qpos.dtype)
            iter_shift += float(np.linalg.norm(delta))

        data.qvel[:] = 0
        total_shift += iter_shift
        last_max_depth = max_depth

        if iter_shift < 1e-8:
            return it + 1, last_max_depth

    mujoco.mj_forward(model, data)
    return int(max_iters), last_max_depth

def run_simulation(
    scene_data: dict,
    xml_path: Path,
    object_meshes: list,
    floor_meshes: list,
    output_dir: Path,
    sim_time: float = 10.0,
    render_hz: float = 30.0,
    realtime: bool = True,
    port: int = 8083,
    resolve_initial_penetration: bool = True,
):
    """
    Run MuJoCo simulation with viser visualization.
    
    Args:
        scene_data: Scene data dict (for point cloud background)
        xml_path: Path to MuJoCo XML file
        object_meshes: List of object trimesh for visualization
        floor_meshes: List of floor mesh data
        output_dir: Directory to save simulation results
        sim_time: Total simulation time in seconds
        render_hz: Visualization update rate
        realtime: Whether to run in real-time
        port: Viser server port
    """
    import mujoco
    import viser
    
    # Load MuJoCo model
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if resolve_initial_penetration:
        iters, max_depth = _resolve_initial_penetration_mujoco(
            mujoco,
            model,
            data,
            object_count=len(object_meshes),
            max_iters=60,
            penetration_tol=1e-4,
            step_scale=0.6,
            max_push_per_iter=0.03,
        )
        print(
            f"[Sim Init] depenetration finished: iterations={iters}, "
            f"remaining_max_depth={max_depth:.6f}"
        )
    
    # Setup viser
    server = viser.ViserServer(port=port)
    print(f"Viser server running at: http://localhost:{port}")
    
    # Add grid and axes
    server.scene.add_grid("grid", width=5.0, height=5.0, plane="xz")
    server.scene.add_frame("origin", show_axes=True, axes_length=0.1, axes_radius=0.005)
    
    pc_data = scene_data["point_cloud"]
    pts = pc_data["points"]
    cols = pc_data["colors"]
    if cols.dtype != np.uint8:
        cols = (np.clip(cols, 0, 1) * 255).astype(np.uint8)

    image_paths = scene_data.get("image_paths")
    num_views = None
    if image_paths is not None:
        num_views = len(image_paths)
    elif scene_data.get("da3_gv_camera_poses") is not None:
        num_views = int(np.asarray(scene_data["da3_gv_camera_poses"]).shape[-3])

    per_view_points: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    point_view_ids: np.ndarray | None = None
    visibility_mask = scene_data.get("visibility_mask")
    image_size_hw = scene_data.get("image_size_hw")
    if visibility_mask is not None and image_size_hw is not None and num_views is not None and num_views > 0:
        try:
            mask_flat = np.asarray(visibility_mask).reshape(-1).astype(bool)
            h0, w0 = int(image_size_hw[0]), int(image_size_hw[1])
            if h0 > 0 and w0 > 0:
                true_indices = np.where(mask_flat)[0]
                if true_indices.shape[0] == pts.shape[0]:
                    point_view_ids = (true_indices // (h0 * w0)).astype(np.int32)
        except Exception:
            point_view_ids = None

    if point_view_ids is not None:
        for vid in range(int(num_views)):
            sel = point_view_ids == vid
            if np.any(sel):
                per_view_points[vid] = (pts[sel], cols[sel])

    pc_handle = None
    pc_handles_by_view: dict[int, object] = {}
    if per_view_points:
        for vid in sorted(per_view_points.keys()):
            v_pts, v_cols = per_view_points[vid]
            pc_handles_by_view[vid] = server.scene.add_point_cloud(
                f"/background_points/view_{vid:04d}",
                points=v_pts,
                colors=v_cols,
                point_size=0.002,
            )
    else:
        pc_handle = server.scene.add_point_cloud(
            "/background_points",
            points=pts,
            colors=cols,
            point_size=0.002,
        )

    scene_render_info = scene_data.get("scene_render") or {}
    render_root_dir = scene_render_info.get("root_dir")
    pre_dir = scene_render_info.get("preprocessed_dir")
    rendered_dir = scene_render_info.get("rendered_dir")
    compare_dir = scene_render_info.get("compare_dir")
    if rendered_dir is None and render_root_dir is not None:
        rendered_dir = os.path.join(render_root_dir, "rendered")
    if compare_dir is None and render_root_dir is not None:
        compare_dir = os.path.join(render_root_dir, "compare")
    if rendered_dir is not None:
        os.makedirs(rendered_dir, exist_ok=True)
    if compare_dir is not None:
        os.makedirs(compare_dir, exist_ok=True)

    gv_camera_poses = scene_data.get("da3_gv_camera_poses")
    if gv_camera_poses is not None:
        gv_camera_poses = np.asarray(gv_camera_poses)
        if gv_camera_poses.ndim == 4:
            gv_camera_poses = gv_camera_poses[0]

    intrinsics = scene_data.get("da3_intrinsics")
    if intrinsics is not None:
        intrinsics = np.asarray(intrinsics)
        if intrinsics.ndim == 4:
            intrinsics = intrinsics[0]

    image_size_hw = scene_data.get("image_size_hw")
    if image_size_hw is None:
        image_size_hw = (720, 1280)
    img_h, img_w = int(image_size_hw[0]), int(image_size_hw[1])

    gs_handle = None
    gs_data = scene_data.get("gaussian_splats", None)
    if gs_data is not None:
        gs_handle = server.scene.add_gaussian_splats(
            "/gaussian_splats",
            centers=np.ascontiguousarray(gs_data["centers"].astype(np.float32)),
            covariances=np.ascontiguousarray(gs_data["covariances"].astype(np.float32)),
            rgbs=np.ascontiguousarray(gs_data["rgbs"].astype(np.uint8)),
            opacities=np.ascontiguousarray(gs_data["opacities"].astype(np.float32)),
        )
    
    # Add floor meshes for visualization
    floor_handles = []
    if floor_meshes:
        for idx, floor_data in enumerate(floor_meshes):
            vertices = floor_data["vertices"]
            faces = floor_data["faces"]
            handle = server.scene.add_mesh_simple(
                f"/floor_{idx}",
                vertices=vertices.astype(np.float32),
                faces=faces.astype(np.uint32),
                color=(128, 128, 128),
                opacity=0.8,
            )
            handle.visible = False
            floor_handles.append(handle)
    
    # Add object meshes for visualization
    obj_handles = []
    for idx, obj_mesh in enumerate(object_meshes):
        obj_colors = None
        if hasattr(obj_mesh, "visual") and obj_mesh.visual is not None:
            obj_colors = getattr(obj_mesh.visual, "vertex_colors", None)
        if obj_colors is not None and len(obj_colors) == len(obj_mesh.vertices):
            handle = server.scene.add_mesh_trimesh(f"/object_{idx}", obj_mesh)
        else:
            handle = server.scene.add_mesh_simple(
                f"/object_{idx}",
                vertices=obj_mesh.vertices.astype(np.float32),
                faces=obj_mesh.faces.astype(np.uint32),
                color=(255, 165, 0),
                opacity=1.0,
            )
        obj_handles.append(handle)

    def update_object_pose():
        """Update object visualization from MuJoCo state."""
        for idx, handle in enumerate(obj_handles):
            body_name = f"object_{idx}"
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            pos = data.xpos[body_id].copy()
            quat = data.xquat[body_id].copy()  # (w, x, y, z)
            handle.position = pos
            handle.wxyz = quat
    
    # Simulation parameters
    sim_steps = int(sim_time / model.opt.timestep)
    render_interval = max(1, int((1.0 / render_hz) / model.opt.timestep))
    
    # Cache states for replay
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()
    cached_states = [(initial_qpos, initial_qvel)]
    
    # GUI controls
    gui = server.gui
    
    with gui.add_folder("Simulation"):
        start_button = gui.add_button("Start")
        pause_button = gui.add_button("Pause")
        reset_button = gui.add_button("Reset")
        progress_slider = gui.add_slider(
            "Progress",
            min=0,
            max=sim_steps,
            step=1,
            initial_value=0,
        )
        status_text = gui.add_text("Status", initial_value="Ready", disabled=True)
    
    with gui.add_folder("Visualization"):
        gui_show_pc = gui.add_checkbox("Show Point Cloud", initial_value=True)
        gui_pc_per_view_enable = gui.add_checkbox(
            "Per-View Point Cloud",
            initial_value=bool(pc_handles_by_view),
            disabled=(not bool(pc_handles_by_view)),
        )
        gui_pc_view_idx = gui.add_slider(
            "Point Cloud View Index",
            min=0,
            max=max(0, (int(num_views) - 1) if num_views is not None else 0),
            step=1,
            initial_value=0,
            disabled=(not bool(pc_handles_by_view)),
        )
        gui_pc_toggle_view = gui.add_button(
            "Toggle Current View",
            disabled=(not bool(pc_handles_by_view)),
        )
        gui_pc_show_all = gui.add_button(
            "Show All Views",
            disabled=(not bool(pc_handles_by_view)),
        )
        gui_pc_view_status = gui.add_text(
            "PointCloud View Status",
            initial_value="single cloud" if not pc_handles_by_view else "All views visible",
            disabled=True,
        )
        gui_show_floor = gui.add_checkbox("Show Floor Mesh", initial_value=False)
        gui_show_gs = gui.add_checkbox(
            "Show Gaussian Splats",
            initial_value=False,
            disabled=(gs_handle is None),
        )
        gui_opacity = gui.add_slider("Object Opacity", min=0.0, max=1.0, step=0.05, initial_value=1.0)

    with gui.add_folder("Render Export"):
        gui_render_all = gui.add_checkbox(
            "Render All DA3 Views",
            initial_value=True,
            disabled=(gv_camera_poses is None),
        )
        gui_render_view_idx = gui.add_slider(
            "Single View Index",
            min=0,
            max=max(0, (len(gv_camera_poses) - 1) if gv_camera_poses is not None else 0),
            step=1,
            initial_value=0,
            disabled=(gv_camera_poses is None),
        )
        gui_render_h = gui.add_number("Render Height", initial_value=img_h, min=64, step=1)
        gui_render_w = gui.add_number("Render Width", initial_value=img_w, min=64, step=1)
        gui_render_btn = gui.add_button(
            "Save Rendered Images",
            disabled=(gv_camera_poses is None or rendered_dir is None),
        )
        gui_render_status = gui.add_text("Render Status", initial_value="Ready", disabled=True)
    if gs_handle is not None:
        gs_handle.visible = False
    
    hidden_views: set[int] = set()

    def _refresh_pc_visibility() -> None:
        if pc_handles_by_view:
            use_per_view = bool(gui_pc_per_view_enable.value)
            for vid, handle in pc_handles_by_view.items():
                if not gui_show_pc.value:
                    handle.visible = False
                elif not use_per_view:
                    handle.visible = True
                else:
                    handle.visible = (vid not in hidden_views)
            visible_count = sum(1 for vid in pc_handles_by_view if vid not in hidden_views)
            total_count = len(pc_handles_by_view)
            if not gui_show_pc.value:
                gui_pc_view_status.value = f"Hidden all ({total_count} views)"
            elif not use_per_view:
                gui_pc_view_status.value = f"Per-view off ({total_count} views)"
            else:
                cur = int(gui_pc_view_idx.value)
                cur_state = "hidden" if cur in hidden_views else "visible"
                gui_pc_view_status.value = f"Visible {visible_count}/{total_count}, current {cur}: {cur_state}"
        elif pc_handle is not None:
            pc_handle.visible = gui_show_pc.value
            gui_pc_view_status.value = "single cloud"

    _refresh_pc_visibility()

    @gui_show_pc.on_update
    def _on_show_pc(_):
        _refresh_pc_visibility()

    @gui_pc_per_view_enable.on_update
    def _on_pc_per_view_enable(_):
        _refresh_pc_visibility()

    @gui_pc_view_idx.on_update
    def _on_pc_view_idx(_):
        _refresh_pc_visibility()

    @gui_pc_toggle_view.on_click
    def _on_pc_toggle_view(_):
        if not pc_handles_by_view:
            return
        cur = int(gui_pc_view_idx.value)
        if cur in hidden_views:
            hidden_views.remove(cur)
        else:
            hidden_views.add(cur)
        _refresh_pc_visibility()

    @gui_pc_show_all.on_click
    def _on_pc_show_all(_):
        hidden_views.clear()
        _refresh_pc_visibility()
    
    @gui_show_floor.on_update
    def _on_show_floor(_):
        for h in floor_handles:
            h.visible = gui_show_floor.value

    @gui_show_gs.on_update
    def _on_show_gs(_):
        if gs_handle is not None:
            gs_handle.visible = gui_show_gs.value
    
    @gui_opacity.on_update
    def _on_opacity(_):
        for h in obj_handles:
            h.opacity = gui_opacity.value

    @gui_render_btn.on_click
    def _on_render_export(_):
        if gv_camera_poses is None:
            gui_render_status.value = "Missing da3_gv_camera_poses"
            return
        if rendered_dir is None:
            gui_render_status.value = "Missing render output dir"
            return

        clients = server.get_clients()
        if len(clients) == 0:
            gui_render_status.value = "No active browser client"
            return
        client = next(iter(clients.values()))

        mode_parts = []
        if gui_show_pc.value:
            mode_parts.append("point_cloud")
        if gui_show_gs.value:
            mode_parts.append("gs")
        mode_tag = "_".join(mode_parts) if mode_parts else "scene"

        rendered_dir_tagged = os.path.join(rendered_dir, mode_tag) if rendered_dir is not None else None
        compare_dir_tagged = os.path.join(compare_dir, mode_tag) if compare_dir is not None else None
        if rendered_dir_tagged is not None:
            os.makedirs(rendered_dir_tagged, exist_ok=True)
        if compare_dir_tagged is not None:
            os.makedirs(compare_dir_tagged, exist_ok=True)

        height = max(64, int(gui_render_h.value))
        width = max(64, int(gui_render_w.value))
        base_h = max(1, int(img_h))
        base_w = max(1, int(img_w))

        if abs((width / max(height, 1)) - (base_w / max(base_h, 1))) > 1e-3:
            print(
                "[Render Export] Warning: target aspect ratio differs from source image_size_hw; "
                "horizontal FoV will change."
            )

        if gui_render_all.value:
            indices = list(range(len(gv_camera_poses)))
        else:
            idx = int(gui_render_view_idx.value)
            idx = max(0, min(idx, len(gv_camera_poses) - 1))
            indices = [idx]

        saved = 0
        compare_saved = 0
        compare_paths: list[str] = []
        for idx in indices:
            pose = gv_camera_poses[idx]
            rot = pose[:3, :3]
            pos = pose[:3, 3]
            wxyz = _rotmat_to_quat_wxyz(rot)

            fov = None
            if intrinsics is not None and idx < len(intrinsics):
                fy = float(intrinsics[idx][1, 1])
                if fy > 1e-6:
                    fy_scaled = fy * (height / float(base_h))
                    fov = float(2.0 * np.arctan2(height * 0.5, fy_scaled))

            try:
                render = client.get_render(
                    height=height,
                    width=width,
                    wxyz=tuple(float(v) for v in wxyz),
                    position=tuple(float(v) for v in pos),
                    fov=fov,
                    transport_format="png",
                )
                out_path = os.path.join(rendered_dir_tagged, f"view_{idx:04d}.png")
                Image.fromarray(render).save(out_path)
                saved += 1

                if pre_dir is not None and compare_dir_tagged is not None:
                    pre_path = os.path.join(pre_dir, f"view_{idx:04d}.png")
                    if os.path.exists(pre_path):
                        pre_im = Image.open(pre_path)
                        ren_im = Image.fromarray(render)
                        compare_im = _build_side_by_side_image(pre_im, ren_im)
                        compare_path = os.path.join(compare_dir_tagged, f"compare_{idx:04d}.png")
                        compare_im.save(compare_path)
                        compare_saved += 1
                        compare_paths.append(compare_path)
            except Exception as exc:
                print(f"[Render Export] view {idx} failed: {exc}")

        if compare_dir_tagged is not None and compare_paths:
            grid_path = os.path.join(compare_dir_tagged, "compare_grid.png")
            _make_compare_grid(compare_paths, grid_path, columns=4)

        gui_render_status.value = (
            f"Saved {saved}/{len(indices)} renders; "
            f"{compare_saved} compare images ({mode_tag})"
        )
        if pre_dir:
            print(f"[Render Export] Preprocessed images dir: {pre_dir}")
        print(f"[Render Export] Rendered images dir: {rendered_dir_tagged}")
        if compare_dir_tagged:
            print(f"[Render Export] Compare images dir: {compare_dir_tagged}")
    
    state = {
        "running": False,
        "step": 0,
        "slider_guard": False,
        "finished": False,
    }
    
    def set_running(value: bool):
        state["running"] = value
        start_button.disabled = value
        pause_button.disabled = not value
    
    def apply_state(step_idx: int):
        """Apply cached state at given step."""
        if step_idx < len(cached_states):
            qpos, qvel = cached_states[step_idx]
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            mujoco.mj_forward(model, data)
            update_object_pose()
            state["slider_guard"] = True
            progress_slider.value = step_idx
            state["slider_guard"] = False
    
    def ensure_state(step_idx: int):
        """Ensure simulation is computed up to step_idx."""
        if step_idx < len(cached_states):
            return
        last_idx = len(cached_states) - 1
        if state["step"] != last_idx:
            data.qpos[:] = cached_states[last_idx][0]
            data.qvel[:] = cached_states[last_idx][1]
            mujoco.mj_forward(model, data)
            state["step"] = last_idx
        while len(cached_states) <= step_idx:
            mujoco.mj_step(model, data)
            state["step"] += 1
            cached_states.append((data.qpos.copy(), data.qvel.copy()))
    
    def reset_sim():
        set_running(False)
        data.qpos[:] = initial_qpos
        data.qvel[:] = initial_qvel
        mujoco.mj_forward(model, data)
        cached_states[:] = [(data.qpos.copy(), data.qvel.copy())]
        state["step"] = 0
        state["finished"] = False
        apply_state(0)
        status_text.value = "Ready"
    
    def save_results():
        """Save simulation results."""
        # Save states
        qpos_stack = np.stack([s[0] for s in cached_states], axis=0)
        qvel_stack = np.stack([s[1] for s in cached_states], axis=0)
        states_path = output_dir / "simulation.npz"
        np.savez_compressed(
            states_path,
            qpos=qpos_stack,
            qvel=qvel_stack,
            timestep=model.opt.timestep,
            sim_steps=sim_steps,
        )
        print(f"Saved simulation states to: {states_path}")
        
        # Save final object meshes with transform
        for idx, obj_mesh in enumerate(object_meshes):
            body_name = f"object_{idx}"
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            pos = data.xpos[body_id]
            quat = data.xquat[body_id]
            transform = trimesh.transformations.quaternion_matrix(quat)
            transform[:3, 3] = pos
            final_mesh = obj_mesh.copy()
            final_mesh.apply_transform(transform)
            final_mesh_path = output_dir / f"object_{idx}_final.obj"
            final_mesh.export(final_mesh_path)
            print(f"Saved final object mesh to: {final_mesh_path}")
    
    @start_button.on_click
    def _on_start(_):
        if state["step"] >= sim_steps:
            reset_sim()
        set_running(True)
        status_text.value = "Running..."
    
    @pause_button.on_click
    def _on_pause(_):
        set_running(False)
        status_text.value = "Paused"
    
    @reset_button.on_click
    def _on_reset(_):
        reset_sim()
    
    @progress_slider.on_update
    def _on_progress(event):
        if state["slider_guard"]:
            return
        set_running(False)
        target = int(event.target.value)
        ensure_state(target)
        if target < len(cached_states) - 1:
            cached_states[:] = cached_states[:target + 1]
        state["step"] = target
        apply_state(target)
        status_text.value = f"Step {target}/{sim_steps}"
    
    # Initial state
    set_running(False)
    apply_state(0)
    
    # Main loop
    next_wall = time.time()
    try:
        while True:
            if not state["running"]:
                time.sleep(0.05)
                continue
            
            if state["step"] >= sim_steps:
                set_running(False)
                state["slider_guard"] = True
                progress_slider.value = sim_steps
                state["slider_guard"] = False
                if not state["finished"]:
                    status_text.value = "Finished!"
                    save_results()
                    state["finished"] = True
                    print("Simulation finished. Press Ctrl+C to exit.")
                time.sleep(0.05)
                continue
            
            # Step simulation
            mujoco.mj_step(model, data)
            state["step"] += 1
            cached_states.append((data.qpos.copy(), data.qvel.copy()))
            
            # Update visualization at render_hz
            if state["step"] % render_interval == 0:
                update_object_pose()
                state["slider_guard"] = True
                progress_slider.value = state["step"]
                state["slider_guard"] = False
                status_text.value = f"Step {state['step']}/{sim_steps}"
                
                if realtime:
                    next_wall += render_interval * model.opt.timestep
                    sleep_time = next_wall - time.time()
                    if sleep_time > 0:
                        time.sleep(sleep_time)
    
    except KeyboardInterrupt:
        print("\nStopping simulation...")
        if len(cached_states) > 1:
            save_results()
