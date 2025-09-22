#!/usr/bin/env python3
"""
Car-like speedometer gauge for network speed.
"""

import tkinter as tk
import math
import random

class NetworkSpeedMonitor(tk.Frame):
    def __init__(self, parent, bg_color='#2a2b41', text='Download',**kwargs):
        super().__init__(parent, bg=bg_color, **kwargs)

        # Measurements
        self.current_download = 0.0
        self.target_download = 0.0
        self.max_speed = 1000.0  # MBps

        # Canvas geometry (center and radius)
        self.width = 300
        self.height = 260
        self.cx = self.width // 2
        self.cy = self.height // 2
        self.radius = 120

        # Angle mapping
        self.start_angle = 225.0
        self.total_angle = 270.0  # sweep clockwise from 225 to -45

        # Build UI
        self._create_widgets(bg_color, text)
        self.is_animating = False
        self._start_animation()

    # ---------------- UI ----------------
    def _create_widgets(self, bg='#0a0f1b', text='Download'):
        download_frame = tk.Frame(self, bg=bg)
        download_frame.pack()

        tk.Label(download_frame, text=text, font=('Arial UI', 18, 'bold'), 
            bg=bg, fg='#E6E6F2').pack(pady=(0, 8))        

        self.canvas = tk.Canvas(download_frame, width=self.width, height=self.height,
                                bg=bg, highlightthickness=0)
        self.canvas.pack()

        # create gauge elements
        self._draw_gauge_base()
        self._create_controls(bg, text='Download')

    def _create_controls(self, bg='#0a0f1b', text='Download'):
        ping_frame = tk.Frame(self, bg=bg)
        ping_frame.pack()
        
        tk.Label(
            ping_frame, text='Ping',
            font=('Arial UI', 11, 'bold'),
            bg=bg, fg="#E6E6F2").pack(side="left")
        
        self.ping_label = tk.Label(ping_frame, text="—",
            font=('Arial UI', 11),
            bg=bg, fg="#E6E6F2")
        self.ping_label.pack(side="left")

        self.ping_unit = tk.Label(ping_frame, text="ms",
            font=('Arial UI', 11),
            bg=bg, fg="#E6E6F2")
        self.ping_unit.pack(side="left")

        # btn_frame = tk.Frame(self, bg=bg)
        # btn_frame.pack(pady=6)
        # tk.Button(btn_frame, text="Test Download", bg='#2a4b8d', fg="#E6E6F2",
        #           command=lambda: self.show_speed(10000/160, 0.25*10)).pack()        
        
    def transform(self, x, y):
        """Transform coordinates: bottom-left logical origin → Tkinter coords"""
        return x, self.height - y

    # ---------------- Drawing ----------------
    def _draw_gauge_base(self):
        c = self.canvas

        r = self.radius
        cx, cy = self.transform(self.cx, self.cy)

        # base dark arc for background
        c.create_arc(cx - r, cy - r, cx + r, cy + r,
                     start=self.start_angle, extent=-self.total_angle,
                     style='arc', width=18, outline='#1f3350')

        # colored zones (segments): green (0-400), yellow (400-800), red (800-1000)
        segments = [(0, 400, '#2e8b57'), (400, 800, '#f0ad4e'), (800, 1000, '#d9534f')]
        for seg_start, seg_end, color in segments:
            seg_start_angle = self.start_angle - (seg_start / self.max_speed) * self.total_angle
            seg_extent = -((seg_end - seg_start) / self.max_speed) * self.total_angle
            c.create_arc(cx - r + 6, cy - r + 6, cx + r - 6, cy + r - 6,
                         start=seg_start_angle, extent=seg_extent,
                         style='arc', width=12, outline=color)

        # labels for major ticks (0,200,...1000)
        label_values = [0, 200, 400, 600, 800, 1000]
        for sv in label_values:
            angle = self._speed_to_angle(sv)
            rad = math.radians(angle)
            label_r = r - 30
            lx = cx + label_r * math.cos(rad)
            ly = cy + label_r * math.sin(rad)

            anchor = self._anchor_for_angle(rad)
            c.create_text(*self.transform(lx, ly), text=str(sv), font=('Lato UI', 11, 'bold'), fill='white', anchor=anchor)

        # needle (line) and tip circle
        # initially point to zero
        tip_x = cx + (r - 6) * math.cos(math.radians(self.start_angle))
        tip_y = cy + (r - 6) * math.sin(math.radians(self.start_angle))
        self.needle = c.create_line(cx, cy, tip_x, tip_y, width=4, fill="#2e92cc", capstyle='round')

        # digital speed text
        self.speed_text = c.create_text(cx, cy + r - 50, text="0.0", font=('Lato UI', 23), fill='white')
        c.create_text(cx, cy + r - 20, text="MBps", font=('Lato UI', 12), fill='#9fb0d3')

    # ---------------- Helpers ----------------
    def _speed_to_angle(self, speed: float) -> float:
        """Map speed (0..max_speed) to gauge angle (degrees)."""
        val = min(max(speed, 0.0), self.max_speed)
        return self.start_angle - (val / self.max_speed) * self.total_angle

    def _anchor_for_angle(self, rad: float) -> str:
        """
        Choose a text anchor ('nw','ne','sw','se','n','s','w','e' or 'center') based on direction.
        This reduces overlaps and looks more natural on a circular scale.
        """
        dx = math.cos(rad)
        dy = math.sin(rad)

        horiz = ''
        vert = ''

        if dx > 0.45:
            horiz = 'w'
        elif dx < -0.45:
            horiz = 'e'

        if dy > 0.45:
            vert = 'n'
        elif dy < -0.45:
            vert = 's'

        anchor = (vert + horiz).lower()
        return anchor if anchor else 'center'

    # ---------------- Animation ----------------
    def _start_animation(self):
        if not getattr(self, 'is_animating', False):
            self.is_animating = True
            self._animate()

    def _animate(self):
        if not self.is_animating:
            return
        # easing for smooth movement
        self.current_download += (self.target_download - self.current_download) * 0.16
        self._update_needle()
        self._update_display()
        self.after(30, self._animate)

    def _update_needle(self):
        """Move needle so that it reaches the outer tick exactly."""
        angle = self._speed_to_angle(self.current_download)
        rad = math.radians(angle)
        tip_r = self.radius - 6  # exactly aligned with outer tick endpoint
        tip_x = self.cx + tip_r * math.cos(rad)
        tip_y = self.cy + tip_r * math.sin(rad)

        # update line
        self.canvas.coords(self.needle, self.cx, self.cy, *self.transform(tip_x, tip_y))
        self.canvas.itemconfig(self.needle, fill="#76bcd8", width=7)

    def _update_display(self):
        # update digital text and ping
        self.canvas.itemconfig(self.speed_text, text=f"{self.current_download:.1f}")
        if self.current_download > 0.01:
            ping = random.randint(28, 48)
            self.ping_label.config(text=str(ping))
        else:
            self.ping_label.config(text="--")

    # ---------------- Public ----------------
    def show_speed(self, size_MB: float, duration_sec: float = 2.0, pause: int = 1.6):
        speed_mbps = size_MB / duration_sec
        self.target_download = min(speed_mbps, self.max_speed)
        # return to zero after duration
        self.after(int(pause * 1000), lambda: setattr(self, 'target_download', 0.0))


# ---------------- run test ----------------
if __name__ == "__main__":
    root = tk.Tk()
    root.title("Network Speed Monitor")
    root.configure(bg='#0a0f1b')
    root.geometry("360x420")

    monitor = NetworkSpeedMonitor(root, bg_color='#0a0f1b')
    monitor.pack(fill='both', expand=True, padx=8, pady=8)

    root.mainloop()
