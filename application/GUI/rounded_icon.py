import tkinter as tk

class RoundedIconButton(tk.Frame):
    def __init__(self, master=None, **kw):
        self.icon = kw.pop('icon', '⟳')
        self.command = kw.pop('command', None)
        
        self.btn_size = 35
        
        super().__init__(master, width=self.btn_size, height=self.btn_size, **kw)
        self.config(bg=master.cget('bg'))
        self.pack_propagate(False)
        
        self.canvas = tk.Canvas(self, bg=self.cget('bg'), highlightthickness=0)
        self.canvas.place(x=0, y=0, width=self.btn_size, height=self.btn_size)
        
        self.after(1, self._draw_button)
        
        self.canvas.bind('<Enter>', self._on_enter)
        self.canvas.bind('<Leave>', self._on_leave)
        self.canvas.bind('<ButtonRelease-1>', self._on_release)
        
    def _draw_button(self):
        # Shadow
        self.shadow = self.canvas.rounded_rectangle(
            3, 3, self.btn_size - 1, self.btn_size - 1,
            fill='#1a1b2e', outline='', radius=18, steps=10
        )
        
        # Main button rectangle
        self.rect = self.canvas.rounded_rectangle(
            2, 2, self.btn_size - 2, self.btn_size - 2,
            fill='#2a2b41', outline='#61dafb', width=1, radius=18, steps=10
        )
        
        # Icon
        self.text_id = self.canvas.create_text(
            self.btn_size // 2, self.btn_size // 2,
            text=self.icon, font=('Segoe UI', 16, 'bold'), anchor='center',
            fill='#90caf9'
        )
    
    def _on_enter(self, event):
        self.canvas.config(cursor='hand2')
        self.canvas.itemconfig(self.rect, outline='#00e5ff', width=1.5)
        self.canvas.itemconfig(self.text_id, fill='#ffffff')

    def _on_leave(self, event):
        self.canvas.config(cursor='')
        self.canvas.itemconfig(self.rect, outline='#61dafb', width=1)
        self.canvas.itemconfig(self.text_id, fill='#90caf9')
    
    def _on_release(self, event):
        if self.command:
            self.command()

# --- Main Application ---
if __name__ == "__main__":
    from rounded_geometry import rounded_rectangle

    tk.Canvas.rounded_rectangle = rounded_rectangle

    def _clear_logs():
        print("Logs have been cleared.")

    root = tk.Tk()
    root.title("Rounded Buttons with Icons")
    root.geometry("250x150")
    root.configure(bg="#2a2b41")

    toolbox_frame = tk.Frame(root, bg="#2a2b41")
    toolbox_frame.pack(pady=20)
    
    # Clear button with icon
    clear_btn = RoundedIconButton(
        toolbox_frame,
        icon="⟳",
        command=_clear_logs
    )
    clear_btn.grid(row=0, column=1, sticky='nw', padx=5, pady=5)

    root.mainloop()
