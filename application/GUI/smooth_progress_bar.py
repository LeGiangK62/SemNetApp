import tkinter as tk

class AnimationState:
    def __init__(self, speed=0.1):
        self.value = 0.0
        self.target = 0.0
        self.speed = speed
        
    def update(self) -> bool:
        if abs(self.target - self.value) < 0.001:
            self.value = self.target
            return False
        
        self.value += (self.target - self.value) * self.speed
        return True

class SmoothProgressBar(tk.Canvas):
    """Custom smooth animated progress bar"""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, height=6, highlightthickness=0, **kwargs)
        self.animation = AnimationState(speed=0.15)
        self.configure(bg='#2a2b41')
        self.bar = self.create_rectangle(0, 0, 0, 6, fill='#0078d4', outline='')
        self._animating = False
        
    def set_progress(self, value: float):
        """Set progress (0.0 to 1.0)"""
        self.animation.target = max(0.0, min(1.0, value))
        if not self._animating:
            self._animate()
    
    def _animate(self):
        """Smooth animation loop"""
        self._animating = True
        if self.animation.update():
            width = self.winfo_width()
            bar_width = width * self.animation.value
            self.coords(self.bar, 0, 0, bar_width, 6)
            self.after(16, self._animate)  # ~60 FPS
        else:
            self._animating = False

# Main test code to run the application locally
if __name__ == "__main__":
    root = tk.Tk()
    root.title("Smooth Scroll & Progress Bar Test")
    root.geometry("400x300")
    root.configure(bg="#2a2b41")

    # Example of SmoothProgressBar
    progress_bar = SmoothProgressBar(root)
    progress_bar.pack(pady=5, padx=10, fill="x")

    # Animate the progress bar after 1 second
    def set_sample_progress():
        progress_bar.set_progress(0.75)
    
    root.after(1000, set_sample_progress)

    root.mainloop()
