import cv2
import numpy as np
import math
import os

def create_hero_background_video(output_path="static/videos/hero-bg.mp4", width=1280, height=720, fps=30, duration_sec=8):
    total_frames = int(fps * duration_sec)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Define video codec
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print("Failed to open VideoWriter with mp4v, trying avc1...")
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Particle setup (seed for reproducibility)
    np.random.seed(42)
    num_particles = 70
    particles = []
    for _ in range(num_particles):
        particles.append({
            'base_x': np.random.uniform(50, width - 50),
            'base_y': np.random.uniform(50, height - 50),
            'radius': np.random.uniform(2.0, 5.0),
            'speed_x': np.random.uniform(1.0, 3.0),
            'speed_y': np.random.uniform(1.0, 3.0),
            'phase': np.random.uniform(0, 2 * math.pi),
            'color': [
                int(np.random.uniform(120, 240)),  # B
                int(np.random.uniform(180, 255)),  # G
                int(np.random.uniform(90, 200))    # R
            ]
        })

    print(f"Rendering {total_frames} frames ({width}x{height} @ {fps}fps)...")
    
    for frame_idx in range(total_frames):
        # Progress parameter [0, 1)
        t = frame_idx / total_frames
        angle = 2.0 * math.pi * t
        
        # 1. Base Gradient Canvas (Deep Midnight Slate)
        # Gradient from top-left (15, 23, 42) to bottom-right (26, 38, 57)
        img = np.zeros((height, width, 3), dtype=np.uint8)
        
        y_indices = np.linspace(0, 1, height)[:, None]
        x_indices = np.linspace(0, 1, width)[None, :]
        
        b = np.clip(30 + 35 * y_indices + 25 * np.sin(angle + x_indices * 2), 0, 255).astype(np.uint8)
        g = np.clip(20 + 25 * y_indices + 15 * np.cos(angle + y_indices * 2), 0, 255).astype(np.uint8)
        r = np.clip(12 + 18 * y_indices, 0, 255).astype(np.uint8)
        
        img[:, :, 0] = b
        img[:, :, 1] = g
        img[:, :, 2] = r
        
        # 2. Glowing Radial Ambient Orbs
        # Orb 1: Top Right (Cyan/Blue)
        cx1 = int(width * 0.75 + 60 * math.cos(angle))
        cy1 = int(height * 0.3 + 40 * math.sin(angle))
        # Orb 2: Bottom Left (Emerald/Mint)
        cx2 = int(width * 0.25 - 50 * math.sin(angle))
        cy2 = int(height * 0.7 + 50 * math.cos(angle))
        
        # Create subtle glowing layer
        glow_layer = np.zeros((height, width, 3), dtype=np.float32)
        cv2.circle(glow_layer, (cx1, cy1), 320, (180, 120, 40), -1) # BGR
        cv2.circle(glow_layer, (cx2, cy2), 350, (80, 200, 80), -1)
        
        # Blur the glow layer
        glow_layer = cv2.GaussianBlur(glow_layer, (151, 151), 0)
        img = np.clip(img.astype(np.float32) + glow_layer * 0.35, 0, 255).astype(np.uint8)
        
        # 3. Flowing Neural Soundwaves (Audio/Voice frequency ribbons)
        num_waves = 5
        for w in range(num_waves):
            wave_pts = []
            wave_freq = 2.0 + w * 0.8
            wave_amp = 35 + w * 18
            wave_phase = angle * (1 if w % 2 == 0 else -1) + w * (math.pi / 3)
            base_y_wave = height * (0.45 + w * 0.08)
            
            # Draw smooth curve
            for x in range(0, width, 8):
                norm_x = x / width
                # Window function to taper at edges
                window = math.sin(math.pi * norm_x)
                y = base_y_wave + math.sin(norm_x * wave_freq * math.pi * 2 + wave_phase) * wave_amp * window
                y += math.cos(norm_x * (wave_freq * 1.5) * math.pi * 2 - wave_phase * 0.5) * (wave_amp * 0.4) * window
                wave_pts.append((x, int(y)))
            
            # Polyline glow & core
            pts_arr = np.array(wave_pts, np.int32).reshape((-1, 1, 2))
            
            # Colors: Emerald to Cyan to Electric Violet
            if w == 0:
                color_glow = (180, 240, 120)
                color_core = (220, 255, 180)
            elif w == 1:
                color_glow = (240, 180, 80)
                color_core = (255, 220, 140)
            elif w == 2:
                color_glow = (120, 220, 140)
                color_core = (180, 255, 200)
            else:
                color_glow = (200, 140, 240)
                color_core = (240, 200, 255)
            
            # Draw glow line
            cv2.polylines(img, [pts_arr], False, color_glow, 4, cv2.LINE_AA)
            cv2.polylines(img, [pts_arr], False, color_core, 1, cv2.LINE_AA)
        
        # 4. Neural Particles & Node Network
        current_particle_coords = []
        for p in particles:
            px = p['base_x'] + 40 * math.cos(angle * p['speed_x'] + p['phase'])
            py = p['base_y'] + 30 * math.sin(angle * p['speed_y'] + p['phase'])
            current_particle_coords.append((px, py, p))
            
            # Draw particle
            pulse = 1.0 + 0.3 * math.sin(angle * 3 + p['phase'])
            r = int(p['radius'] * pulse)
            cv2.circle(img, (int(px), int(py)), r + 3, (p['color'][0]//3, p['color'][1]//3, p['color'][2]//3), -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), int(py)), r, tuple(p['color']), -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), int(py)), max(1, r - 2), (255, 255, 255), -1, cv2.LINE_AA)
            
        # 5. Connect close particles with neural laser links
        for i in range(len(current_particle_coords)):
            x1, y1, _ = current_particle_coords[i]
            for j in range(i + 1, len(current_particle_coords)):
                x2, y2, _ = current_particle_coords[j]
                dist_sq = (x1 - x2)**2 + (y1 - y2)**2
                if dist_sq < 14000: # ~118px threshold
                    alpha = 1.0 - (math.sqrt(dist_sq) / 118.0)
                    line_color = (
                        int(180 * alpha),
                        int(230 * alpha),
                        int(140 * alpha)
                    )
                    cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), line_color, 1, cv2.LINE_AA)
        
        # 6. Equalizer Frequency Bars in Lower Corner (Futuristic Audio Meter)
        num_bars = 28
        bar_w = 4
        bar_gap = 4
        start_x = width - (num_bars * (bar_w + bar_gap) + 60)
        base_y = height - 60
        
        for b_idx in range(num_bars):
            bx = start_x + b_idx * (bar_w + bar_gap)
            bar_h = 12 + 45 * abs(math.sin(angle * (1.5 + (b_idx % 4) * 0.5) + b_idx * 0.4))
            bar_color = (
                int(200 + 40 * math.sin(b_idx * 0.2)),
                int(230 - 30 * math.cos(b_idx * 0.2)),
                int(100 + 80 * math.sin(angle + b_idx * 0.1))
            )
            cv2.rectangle(img, (bx, int(base_y - bar_h)), (bx + bar_w, base_y), bar_color, -1)
            # Cap dot
            cv2.circle(img, (bx + bar_w // 2, int(base_y - bar_h - 4)), 1, (255, 255, 255), -1)

        out.write(img)
    
    out.release()
    print(f"Successfully generated hero background video at {output_path} (Size: {os.path.getsize(output_path)} bytes)")

if __name__ == "__main__":
    create_hero_background_video()
