import tkinter as tk

class MediaControl(tk.Canvas):
    def __init__(self, parent, command_map=None, **kwargs):
        super().__init__(parent, bg="#2a2b41", highlightthickness=0, **kwargs)

        # States
        self.states = ["Play", "Pause"]
        self.current_state = 0
        self.command_map = command_map or {}

        # Create items (placeholders, positions updated on resize)
        self.circle = self.create_oval(0, 0, 0, 0, fill="#2a2b41", outline="#00CED1")
        
        self.play_icon = self.create_polygon(0, 0, 0, 0, 0, 0, fill="white", outline="")
        self.pause_icon1 = self.create_rectangle(0, 0, 0, 0, fill="white", outline="")
        self.pause_icon2 = self.create_rectangle(0, 0, 0, 0, fill="white", outline="")

        # Show initial state
        self.show_state("Play")

        # Bind click to the circle and all icons to toggle the state
        for item in [self.circle, self.play_icon, self.pause_icon1, self.pause_icon2]:
            self.tag_bind(item, "<Button-1>", self.toggle)

        # Redraw on resize
        self.bind("<Configure>", self._resize)

    def _resize(self, event):
        """Redraw shapes based on current widget size"""
        w, h = event.width, event.height
        size = min(w, h) * 0.9  # shrink to 90% of bar height
        center_x, center_y = w / 2, h / 2
        pad = size * 0.05  # A smaller pad for better fit

        # Circle
        self.coords(self.circle,
                    center_x - size / 2 + pad, center_y - size / 2 + pad,
                    center_x + size / 2 - pad, center_y + size / 2 - pad)

        # Play triangle
        play_size = size * 0.2
        self.coords(self.play_icon,
                    center_x - play_size * 0.6, center_y - play_size * 0.8,
                    center_x - play_size * 0.6, center_y + play_size * 0.8,
                    center_x + play_size * 0.9, center_y)

        # Pause bars
        bar_w = size * 0.1
        bar_h = size * 0.4
        gap = size * 0.05 # Increased gap for better separation
        self.coords(self.pause_icon1,
                    center_x - gap - bar_w, center_y - bar_h / 2,
                    center_x - gap, center_y + bar_h / 2)
        self.coords(self.pause_icon2,
                    center_x + gap, center_y - bar_h / 2,
                    center_x + gap + bar_w, center_y + bar_h / 2)
                    
    def show_state(self, state):
        """Show the correct icon for the given state"""
        # Hide all
        self.itemconfigure(self.play_icon, state="hidden")
        self.itemconfigure(self.pause_icon1, state="hidden")
        self.itemconfigure(self.pause_icon2, state="hidden")

        # Show requested
        if state == "Play":
            self.itemconfigure(self.play_icon, state="normal")
        elif state == "Pause":
            self.itemconfigure(self.pause_icon1, state="normal")
            self.itemconfigure(self.pause_icon2, state="normal")

    def toggle(self, event=None):
        """Switch to the next state"""
        state = self.states[self.current_state]
        self.command_map[state]()

        self.current_state = (self.current_state + 1) % len(self.states)
        state = self.states[self.current_state]
        self.show_state(state)

# ===== Local Test =====
if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg="#f0f0f0")

    # Control bar
    control_bar = tk.Frame(root, bg="#ddd", height=50)
    control_bar.pack(fill="x", padx=10, pady=10)

    def start_node():
        print("▶ Start Node executed")

    def pause_node():
        print("⏸ Pause Node executed")

    # Media button (now scales smaller inside bar)
    media_btn = MediaControl(
        control_bar,
        command_map={"Play": start_node, "Pause": pause_node},
        height=50, width=50  # keep it square
    )
    media_btn.pack(side="left", padx=10, pady=5)

    root.mainloop()
