import tkinter as tk
import math

def rounded_rectangle(self, x1, y1, x2, y2, radius=15, steps=10, **kwargs):
    """Create a very smooth rounded rectangle using many points"""
    if radius > min(x2 - x1, y2 - y1) / 2:
        radius = min(x2 - x1, y2 - y1) / 2
    
    points = []
    
    # Top-left corner
    for i in range(steps + 1):
        angle = math.pi + (math.pi/2) * (i/steps)
        points.extend([
            x1 + radius + radius * math.cos(angle),
            y1 + radius + radius * math.sin(angle)
        ])
    
    # Top-right corner
    for i in range(steps + 1):
        angle = -math.pi/2 + (math.pi/2) * (i/steps)
        points.extend([
            x2 - radius + radius * math.cos(angle),
            y1 + radius + radius * math.sin(angle)
        ])
    
    # Bottom-right corner
    for i in range(steps + 1):
        angle = 0 + (math.pi/2) * (i/steps)
        points.extend([
            x2 - radius + radius * math.cos(angle),
            y2 - radius + radius * math.sin(angle)
        ])
    
    # Bottom-left corner
    for i in range(steps + 1):
        angle = math.pi/2 + (math.pi/2) * (i/steps)
        points.extend([
            x1 + radius + radius * math.cos(angle),
            y2 - radius + radius * math.sin(angle)
        ])
    
    return self.create_polygon(points, smooth=True, **kwargs)