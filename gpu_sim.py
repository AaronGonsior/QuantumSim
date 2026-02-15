import taichi as ti
import math
import random
import time
import os
import numpy as np
from PIL import Image

# Initialize Taichi - Force CPU for stability on this machine
ti.init(arch=ti.cpu)

# --- Constants & Parameters ---
# Reduced size factor to fit in GPU VRAM (OpenGL limit)
sizeFactor = 3 
width = int(250 * sizeFactor)
height = int(120 * sizeFactor)
depth = int(120 * sizeFactor)
resolution = 1.0 # Adjust resolution so physics scale remains similar

dt = 0.15
steps = 5000
save_interval = 100

W, H, D = float(width), float(height), float(depth)

# --- Fields ---
# Wavefunction: Real and Imaginary parts
psi = ti.Vector.field(2, dtype=float, shape=(width, height, depth))
# Accumulator for visualization
accumulator = ti.field(dtype=float, shape=(width, height, depth))
# Potential grid (V_real, V_imag)
# V_imag is for absorption
potential = ti.Vector.field(2, dtype=float, shape=(width, height, depth))
# Material ID (for raytracing/debug, though we mainly use potential)
materials = ti.field(dtype=int, shape=(width, height, depth))

# --- Material Constants ---
MAT_VACUUM = 0
MAT_GLASS = 1
MAT_WALL = 2
MAT_MIRROR = 3
MAT_ABSORBING = 4

# --- Helper Kernels ---

@ti.kernel
def init_grid():
    for i, j, k in potential:
        potential[i, j, k] = [0.0, 0.0]
        materials[i, j, k] = MAT_VACUUM
        psi[i, j, k] = [0.0, 0.0]
        accumulator[i, j, k] = 0.0

@ti.kernel
def set_box(x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, mat: int, v_real: float, v_imag: float):
    for i, j, k in potential:
        if i >= x1 and i < x2 and j >= y1 and j < y2 and k >= z1 and k < z2:
            materials[i, j, k] = mat
            potential[i, j, k] = [v_real, v_imag]

@ti.kernel
def set_sphere(cx: int, cy: int, cz: int, r: float, mat: int, v_real: float, v_imag: float):
    r_sq = r * r
    for i, j, k in potential:
        dx = float(i - cx)
        dy = float(j - cy)
        dz = float(k - cz)
        if dx*dx + dy*dy + dz*dz <= r_sq:
            materials[i, j, k] = mat
            potential[i, j, k] = [v_real, v_imag]

@ti.kernel
def set_cylinder(cx: int, cy: int, cz: int, r: float, length: int, mat: int, v_real: float, v_imag: float):
    r_sq = r * r
    for i, j, k in potential:
        if i >= cx and i < cx + length:
            dy = float(j - cy)
            dz = float(k - cz)
            if dy*dy + dz*dz <= r_sq:
                materials[i, j, k] = mat
                potential[i, j, k] = [v_real, v_imag]

@ti.kernel
def apply_boundary_absorption():
    border = 10
    for i, j, k in potential:
        if i < border or i >= width - border or \
           j < border or j >= height - border or \
           k < border or k >= depth - border:
            
            dist = 0.0
            if i < border: dist = max(dist, float(border - i))
            if i >= width - border: dist = max(dist, float(i - (width - border)))
            if j < border: dist = max(dist, float(border - j))
            if j >= height - border: dist = max(dist, float(j - (height - border)))
            if k < border: dist = max(dist, float(border - k))
            if k >= depth - border: dist = max(dist, float(k - (depth - border)))
            
            # Add absorption
            v_imag = -2.0 * (dist / float(border))
            # Combine with existing potential (keep minimum so we don't overwrite strong absorbers)
            current = potential[i, j, k]
            potential[i, j, k] = [current[0], min(current[1], v_imag)]

# --- Solver Kernels ---

@ti.func
def laplacian(p, i, j, k):
    # 7-point stencil
    center = p[i, j, k]
    
    # Neighbors with boundary checks (Dirichlet BCs implicitly 0)
    # Taichi handles out-of-bounds somewhat, but explicit is safer or padding
    # Here we assume border absorption kills waves before edges
    
    # For simplicity in Taichi, we can use coordinate offsets which return 0 if OOB
    # But standard access might error. Let's use helper or simply assume grid is large enough.
    # Actually, simple index arithmetic is fine if we loop 1..N-1
    
    sum_val = ti.Vector([0.0, 0.0])
    
    # X
    if i > 0: sum_val += p[i-1, j, k]
    if i < width-1: sum_val += p[i+1, j, k]
    # Y
    if j > 0: sum_val += p[i, j-1, k]
    if j < height-1: sum_val += p[i, j+1, k]
    # Z
    if k > 0: sum_val += p[i, j, k-1]
    if k < depth-1: sum_val += p[i, j, k+1]
    
    return sum_val - 6.0 * center

@ti.kernel
def compute_derivative(p: ti.template(), out_k: ti.template()):
    idx2 = 1.0 / (resolution * resolution)
    kin_factor = -0.5 * idx2
    
    for i, j, k in p:
        # Laplacian part (Kinetic)
        lap = laplacian(p, i, j, k)
        # Kinetic = -0.5 * lap * i (wait, Schrodinger: i d/dt psi = H psi => d/dt psi = -i H psi)
        # H = -0.5 del^2 + V
        # H psi = -0.5 del^2 psi + V psi
        # d/dt psi = -i * (-0.5 * del^2 psi + V psi)
        #          = 0.5i del^2 psi - i V psi
        
        # Taichi Complex: [Real, Imag]
        # i * (a + bi) = -b + ai
        
        # Kinetic Term: -0.5 * del^2 * psi
        # We want -i * Kinetic = -i * (-0.5 * del^2) = 0.5i * del^2
        
        # k_real = -0.5 * (lap.r + lap.i i)
        # -i * k = -i * -0.5 * lap
        #        = 0.5i * (lr + li i) = 0.5 * (lr i - li) = -0.5 li + 0.5 lr i
        
        k_term = ti.Vector([-0.5 * lap[1] * idx2, 0.5 * lap[0] * idx2])
        
        # Potential Term
        # V = Vr + i Vi
        # V psi = (Vr + i Vi)(pr + i pi) = (Vr pr - Vi pi) + i(Vr pi + Vi pr)
        # -i (V psi) = -i (...) = (Vr pi + Vi pr) - i(Vr pr - Vi pi)
        
        v = potential[i, j, k]
        psi_val = p[i, j, k]
        
        v_psi_r = v[0] * psi_val[0] - v[1] * psi_val[1]
        v_psi_i = v[0] * psi_val[1] + v[1] * psi_val[0]
        
        pot_term = ti.Vector([v_psi_i, -v_psi_r])
        
        out_k[i, j, k] = k_term + pot_term

# Temporary fields for RK4
k1 = ti.Vector.field(2, dtype=float, shape=(width, height, depth))
k2 = ti.Vector.field(2, dtype=float, shape=(width, height, depth))
k3 = ti.Vector.field(2, dtype=float, shape=(width, height, depth))
k4 = ti.Vector.field(2, dtype=float, shape=(width, height, depth))
tmp_psi = ti.Vector.field(2, dtype=float, shape=(width, height, depth))

@ti.kernel
def rk4_combine_step(p: ti.template(), k: ti.template(), out: ti.template(), scale: float):
    for I in ti.grouped(p):
        out[I] = p[I] + k[I] * scale

@ti.kernel
def rk4_final_step(p: ti.template(), dt: float):
    for I in ti.grouped(p):
        p[I] += (dt / 6.0) * (k1[I] + 2*k2[I] + 2*k3[I] + k4[I])

def evolve_rk4(dt):
    # K1
    compute_derivative(psi, k1)
    # Tmp = psi + 0.5*dt*K1
    rk4_combine_step(psi, k1, tmp_psi, 0.5*dt)
    
    # K2
    compute_derivative(tmp_psi, k2)
    # Tmp = psi + 0.5*dt*K2
    rk4_combine_step(psi, k2, tmp_psi, 0.5*dt)
    
    # K3
    compute_derivative(tmp_psi, k3)
    # Tmp = psi + dt*K3
    rk4_combine_step(psi, k3, tmp_psi, dt)
    
    # K4
    compute_derivative(tmp_psi, k4)
    
    # Final
    rk4_final_step(psi, dt)

# --- Source Injection ---

@ti.kernel
def inject_gaussian_pulse(x0: float, y0: float, z0: float, sigma: float, kx: float, ky: float, kz: float):
    for i, j, k in psi:
        px, py, pz = float(i), float(j), float(k)
        dist_sq = (px-x0)**2 + (py-y0)**2 + (pz-z0)**2
        
        if dist_sq < 16 * sigma * sigma:
            env = ti.exp(-dist_sq / (2 * sigma * sigma))
            phase_arg = kx*px + ky*py + kz*pz
            # exp(i theta) = cos + i sin
            phase = ti.Vector([ti.cos(phase_arg), ti.sin(phase_arg)])
            
            psi[i, j, k] += env * phase

@ti.kernel
def inject_incoherent_source(x0: float, y0: float, z0: float, sigma: float, freq: float):
    for i, j, k in psi:
        px, py, pz = float(i), float(j), float(k)
        dist_sq = (px-x0)**2 + (py-y0)**2 + (pz-z0)**2

        if dist_sq < 16 * sigma * sigma:
            dist = ti.sqrt(dist_sq)
            env = ti.exp(-dist_sq / (2 * sigma * sigma))
            
            # Regular prop phase
            prop_phase_arg = freq * dist
            prop_phase = ti.Vector([ti.cos(prop_phase_arg), ti.sin(prop_phase_arg)])
            
            # Random noise phase
            rand_val = ti.random() * 2.0 * math.pi
            noise_phase = ti.Vector([ti.cos(rand_val), ti.sin(rand_val)])
            
            # Combine: env/dist * prop * noise
            # Multiplication of complex numbers (a+bi)(c+di) = (ac-bd) + (ad+bc)i
            
            # First prop * noise
            comb_r = prop_phase[0]*noise_phase[0] - prop_phase[1]*noise_phase[1]
            comb_i = prop_phase[0]*noise_phase[1] + prop_phase[1]*noise_phase[0]
            
            factor = env 
            if dist > 0: factor = env / dist
            
            psi[i, j, k] += ti.Vector([factor * comb_r, factor * comb_i])

@ti.kernel
def accumulate_intensity():
    for I in ti.grouped(psi):
        val = psi[I]
        dens = val[0]*val[0] + val[1]*val[1]
        accumulator[I] += dens

# --- Rendering ---
# We need to replicate RenderSensorPlane
# Cam parameters from main.go
camBackX = int(0.044 * W)
sensorPlaneX = float(camBackX + 1)
camBoxHalfSize = 0.19 * H
sensorSize = 2.0 * camBoxHalfSize * 0.87
sensorCenterY = 0.50 * H
sensorCenterZ = 0.50 * D

# Output image field
img_field = ti.Vector.field(4, dtype=ti.u8, shape=(width, width)) # Square output

@ti.kernel
def render_sensor(overlay_diam: float):
    # Iterate over image pixels
    for x, y in img_field:
        # Map pixel to sensor plane
        # u, v from -1 to 1
        u = (float(x) / float(width)) * 2.0 - 1.0
        v = (float(y) / float(width)) * 2.0 - 1.0
        v = -v # Flip Y
        
        # Sensor dimensions
        half_size = sensorSize / 2.0
        
        # Physical position on sensor plane (YZ plane at sensorPlaneX)
        py = sensorCenterY + v * half_size
        pz = sensorCenterZ + u * half_size # Right vector corresponds to Z axis? 
        # Wait, in Go: Up=Y, Right=Cross(Forward, Up). Forward=(1,0,0). Right=(0,0,1).
        # So U maps to Z, V maps to Y.
        
        # Grid indices
        gx = int(sensorPlaneX)
        gy = int(py)
        gz = int(pz)
        
        dens = 0.0
        mat = 0
        
        if gx >= 0 and gx < width and gy >= 0 and gy < height and gz >= 0 and gz < depth:
            dens = accumulator[gx, gy, gz]
            if dens == 0:
                 val = psi[gx, gy, gz]
                 dens = val[0]*val[0] + val[1]*val[1]
            mat = materials[gx, gy, gz]
            
        # Visualization Scale
        # We need a max density for scaling. Hard to do globally in kernel.
        # Let's just use a fixed reasonable scalar or pass it in.
        # For now, arbitrary scale like the Go code likely produces small numbers.
        # Let's amplify.
        val = dens * 500.0 # Adjust this!
        if val > 1.0: val = 1.0
        
        intensity = int(val * 255)
        r, g, b = 0, intensity, intensity
        
        if mat == MAT_WALL or mat == MAT_MIRROR:
            r, g, b = 100, 0, 0
        elif mat == MAT_ABSORBING:
            r, g, b = 50, 50, 50
            
        # Overlay
        if overlay_diam > 0:
            # Convert pixel coords to distance
            cx, cy = float(width)/2.0, float(width)/2.0
            dx, dy = float(x)-cx, float(y)-cy
            dist_px = ti.sqrt(dx*dx + dy*dy)
            
            scale = float(width) / sensorSize
            rad_px = (overlay_diam / 2.0) * scale
            
            if abs(dist_px - rad_px) < 1.5:
                r, g, b = 255, 50, 50
                
        img_field[x, y] = [r, g, b, 255]

def save_frame(path, overlay_diam=0.0):
    render_sensor(overlay_diam)
    arr = img_field.to_numpy()
    img = Image.fromarray(arr)
    img.save(path)

def render_raytrace_scene(filename, sourcePos):
    # Re-implement basic raycasting for scene overview
    scene_img = ti.Vector.field(4, dtype=ti.u8, shape=(800, 600))
    
    # Camera (Scene Overview)
    # Pos: 0.83 W, 1.08 H, 1.08 D
    camPos = ti.Vector([0.83 * W, 1.08 * H, 1.08 * D])
    camTarget = ti.Vector([0.22 * W, 0.50 * H, 0.50 * D])
    camUp = ti.Vector([0.0, 1.0, 0.0])
    
    forward = (camTarget - camPos).normalized()
    right = forward.cross(camUp).normalized()
    up = right.cross(forward).normalized()
    
    fov = 60.0 * math.pi / 180.0
    aspect = 800.0 / 600.0
    halfWidth = math.tan(fov / 2.0)
    halfHeight = halfWidth / aspect
    
    @ti.kernel
    def raycast():
        for x, y in scene_img:
            # U, V
            u = (float(x) / 800.0) * 2.0 - 1.0
            v = (float(y) / 600.0) * 2.0 - 1.0
            v = -v
            
            offset = right * (u * halfWidth) + up * (v * halfHeight)
            rayDir = (forward + offset).normalized()
            rayPos = camPos
            
            col = ti.Vector([10, 10, 20]) # Background
            
            # March
            dist = 0.0
            maxDist = 2000.0
            hit = 0
            hitMat = 0
            
            # Optimized marching
            while dist < maxDist:
                p = rayPos + rayDir * dist
                
                # Check Source
                s_dist_vec = p - ti.Vector([sourcePos[0], sourcePos[1], sourcePos[2]])
                if s_dist_vec.dot(s_dist_vec) < 9.0: # r=3
                    hit = 1
                    hitMat = 999
                    col = ti.Vector([255, 255, 0])
                    break
                
                # Check Grid
                gx = int(p[0] / resolution)
                gy = int(p[1] / resolution)
                gz = int(p[2] / resolution)
                
                if gx >= 0 and gx < width and gy >= 0 and gy < height and gz >= 0 and gz < depth:
                    mat = materials[gx, gy, gz]
                    if mat != MAT_VACUUM:
                        hit = 1
                        hitMat = mat
                        
                        # Coloring
                        if mat == MAT_WALL: col = ti.Vector([200, 50, 50])
                        elif mat == MAT_ABSORBING: col = ti.Vector([120, 120, 120])
                        elif mat == MAT_MIRROR: col = ti.Vector([220, 220, 220])
                        elif mat == MAT_GLASS: col = ti.Vector([100, 200, 250])
                        break
                
                dist += resolution * 0.5 # Step size
                
            scene_img[x, y] = [col[0], col[1], col[2], 255]

    raycast()
    arr = scene_img.to_numpy()
    img = Image.fromarray(arr)
    img.save(filename)

def render_expected_outline(filename, width, sensorSize, projDiam):
    img = Image.new('RGBA', (width, width), (0, 0, 30, 255))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    
    scale = float(width) / sensorSize
    rad_px = (projDiam / 2.0) * scale
    
    cx, cy = width/2, width/2
    # Draw Sphere (White filled)
    draw.ellipse([cx-rad_px, cy-rad_px, cx+rad_px, cy+rad_px], fill=(255, 255, 255, 255))
    # Draw Outline (Red stroke)
    draw.ellipse([cx-rad_px, cy-rad_px, cx+rad_px, cy+rad_px], outline=(255, 50, 50, 255), width=2)
    
    img.save(filename)

# --- Main Execution ---

def format_duration(seconds):
    seconds = int(round(seconds))
    h = seconds // 3600
    seconds %= 3600
    m = seconds // 60
    s = seconds % 60
    if h > 0:
        return f"{h}h{m}m{s}s"
    if m > 0:
        return f"{m}m{s}s"
    return f"{s}s"

if __name__ == "__main__":
    print("Initializing GPU Simulation...")
    init_grid()
    
    # Build Scene (Replicating Go logic)
    # Sphere
    sphereX = int(0.5 * W) # Updated from 0.65
    sphereY = int(0.50 * H)
    sphereZ = int(0.50 * D)
    sphereRadius = 0.12 * H
    set_sphere(sphereX, sphereY, sphereZ, sphereRadius, MAT_MIRROR, 10.0, 0.0)
    
    # Camera
    camFrontX = int(0.21 * W)
    camBackX = int(0.044 * W)
    wallThickness = 5
    
    innerBackX = camBackX + 1
    innerFrontX = camFrontX
    innerY1 = int(0.5*H - 0.19*H) + 1
    innerY2 = int(0.5*H + 0.19*H) - 1
    innerZ1 = int(0.5*D - 0.19*H) + 1
    innerZ2 = int(0.5*D + 0.19*H) - 1
    
    outerBackX = innerBackX - wallThickness
    outerFrontX = innerFrontX + wallThickness
    outerY1 = innerY1 - wallThickness
    outerY2 = innerY2 + wallThickness
    outerZ1 = innerZ1 - wallThickness
    outerZ2 = innerZ2 + wallThickness
    
    # Front Wall
    set_box(innerFrontX, outerY1, outerZ1, outerFrontX, outerY2, outerZ2, MAT_ABSORBING, 10.0, -5.0)
    # Pinhole
    pinholeY = int(0.50 * H)
    pinholeZ = int(0.50 * D)
    pinholeRadius = 0.02 * H
    # Using cylinder vacuum to drill
    set_cylinder(innerFrontX, pinholeY, pinholeZ, pinholeRadius, wallThickness+2, MAT_VACUUM, 0.0, 0.0)
    
    # Lens Hood
    hoodLength = int(0.039 * W)
    hoodOuter = 0.09 * H
    hoodInner = 0.06 * H
    hoodStart = outerFrontX
    set_cylinder(hoodStart, pinholeY, pinholeZ, hoodOuter, hoodLength, MAT_ABSORBING, 10.0, -5.0)
    set_cylinder(hoodStart, pinholeY, pinholeZ, hoodInner, hoodLength, MAT_VACUUM, 0.0, 0.0)
    
    # Back & Side Walls
    set_box(outerBackX, outerY1, outerZ1, innerBackX, outerY2, outerZ2, MAT_ABSORBING, 10.0, -5.0)
    set_box(outerBackX, outerY1, outerZ1, outerFrontX, innerY1, outerZ2, MAT_ABSORBING, 10.0, -5.0)
    set_box(outerBackX, innerY2, outerZ1, outerFrontX, outerY2, outerZ2, MAT_ABSORBING, 10.0, -5.0)
    set_box(outerBackX, outerY1, outerZ1, outerFrontX, outerY2, innerZ1, MAT_ABSORBING, 10.0, -5.0)
    set_box(outerBackX, outerY1, innerZ2, outerFrontX, outerY2, outerZ2, MAT_ABSORBING, 10.0, -5.0)
    
    # Boundary Absorption
    apply_boundary_absorption()
    
    # Source Pos
    sourceX = float(outerFrontX) * 0.95
    sourceY = 0.875 * H
    sourceZ = 0.625 * D
    
    # Geometric Calc for Overlay
    u_dist = float(sphereX - camFrontX)
    v_dist = float(camFrontX - (camBackX + 1))
    mag = v_dist / u_dist
    proj_diam = (2.0 * sphereRadius) * mag
    
    # Prepare Output Dirs
    ts = time.strftime("%Y%m%d_%H%M%S")
    base_dir = f"out/{ts}_3d_pinhole_gpu"
    os.makedirs(f"{base_dir}/quantum/pure", exist_ok=True)
    os.makedirs(f"{base_dir}/quantum/overlay", exist_ok=True)
    os.makedirs(f"{base_dir}/raytracing", exist_ok=True)
    
    # Render Raytracing Overviews
    print("Generating Raytraced Scene Overview...")
    render_raytrace_scene(f"{base_dir}/raytracing/scene_overview.png", [sourceX, sourceY, sourceZ])
    
    print("Generating Expected Sensor Outline...")
    render_expected_outline(f"{base_dir}/raytracing/expected_outline.png", width, sensorSize, proj_diam)
    
    print(f"Running {steps} steps on GPU...")

    start_time = time.time()
    velocityMode = False
    
    for i in range(steps):
        # Source Injection
        sigma = 0.025 * H
        avg_photons = 10
        for _ in range(avg_photons):
            freq = random.uniform(1.0, 2.5)
            
            # Random direction
            theta = random.random() * 2.0 * math.pi
            phi = random.random() * math.pi
            
            kx = freq * math.sin(phi) * math.cos(theta)
            ky = freq * math.sin(phi) * math.sin(theta)
            kz = freq * math.cos(phi)
            
            if velocityMode:
                inject_gaussian_pulse(sourceX, sourceY, sourceZ, sigma, kx, ky, kz)
            else:
                inject_incoherent_source(sourceX, sourceY, sourceZ, sigma, freq)
        
        accumulate_intensity()
        
        if i % save_interval == 0:
            save_frame(f"{base_dir}/quantum/pure/frame_{i:06d}.png", 0.0)
            save_frame(f"{base_dir}/quantum/overlay/frame_{i:06d}.png", proj_diam)
            
        evolve_rk4(dt)
        
        if i % 10 == 0 and i > 0:
            elapsed = time.time() - start_time
            avg_step_duration = elapsed / i
            remaining_steps = steps - i
            eta_seconds = avg_step_duration * remaining_steps
            eta_str = format_duration(eta_seconds)
            print(f"\rStep: {i} / {steps} | ETA: {eta_str}   ", end="", flush=True)
            
    print("Generating GIFs...")
    import glob
    
    # Pure GIF
    frames = sorted(glob.glob(f"{base_dir}/quantum/pure/*.png"))
    if frames:
        imgs = [Image.open(f) for f in frames]
        imgs[0].save(f"{base_dir}/simulation_3d_pinhole_pure.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0)
        
    # Overlay GIF
    frames = sorted(glob.glob(f"{base_dir}/quantum/overlay/*.png"))
    if frames:
        imgs = [Image.open(f) for f in frames]
        imgs[0].save(f"{base_dir}/simulation_3d_pinhole_overlay.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0)

    print("GPU Simulation Complete.")
