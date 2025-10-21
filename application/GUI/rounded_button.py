import tkinter as tk

class RoundedButton(tk.Frame):
    def __init__(self, master=None, **kw):
        self.text = kw.pop('text', '')
        self.command = kw.pop('command', None)
        self.status = kw.pop('status', False)  # Added status parameter
        self.btn_width = 150
        self.btn_height = 36
        
        super().__init__(master, width=self.btn_width, height=self.btn_height, **kw)
        self.config(bg=master.cget('bg'))
        self.pack_propagate(False)
        
        self.canvas = tk.Canvas(self, bg=self.cget('bg'), highlightthickness=0)
        self.canvas.place(x=0, y=0, width=self.btn_width, height=self.btn_height)
        
        self.after(1, self._draw_button)
        
        self.canvas.bind('<Enter>', self._on_enter)
        self.canvas.bind('<Leave>', self._on_leave)
        self.canvas.bind('<Button-1>', self._on_press)
        self.canvas.bind('<ButtonRelease-1>', self._on_release)
    
    def _draw_button(self):
        # Shadow
        self.shadow = self.canvas.rounded_rectangle(
            3, 3, self.btn_width-1, self.btn_height-1,
            fill='#1a1b2e', outline='', radius=18, steps=10
        )
        
        # Button colors based on status
        if self.status:
            fill_color = '#2a2b41'
            outline_color = '#61dafb'
            text_color = '#90caf9'
        else:
            fill_color = '#1e1f2e'
            outline_color = '#404050'
            text_color = '#505060'
        
        self.rect = self.canvas.rounded_rectangle(
            2, 2, self.btn_width-2, self.btn_height-2,
            fill=fill_color, outline=outline_color, width=1,
            radius=18, steps=10
        )
        
        self.text_id = self.canvas.create_text(
            self.btn_width//2, self.btn_height//2,
            text=self.text, fill=text_color,
            font=('Segoe UI', 10), anchor='center'
        )
        
        # Update event bindings based on status
        self._update_bindings()
    
    def _update_bindings(self):
        """Update event bindings based on status"""
        if self.status:
            self.canvas.bind('<Button-1>', self._on_press)
            self.canvas.bind('<ButtonRelease-1>', self._on_release)
            self.canvas.config(cursor='')
        else:
            self.canvas.unbind('<Button-1>')
            self.canvas.unbind('<ButtonRelease-1>')
            self.canvas.config(cursor='')
    
    def set_status(self, status):
        """Update button status (enabled/disabled)"""
        self.status = status
        
        if self.status:
            # Enable button
            self.canvas.itemconfig(self.rect, fill='#2a2b41', outline='#61dafb')
            self.canvas.itemconfig(self.text_id, fill='#90caf9')
        else:
            # Disable button
            self.canvas.itemconfig(self.rect, fill='#1e1f2e', outline='#404050')
            self.canvas.itemconfig(self.text_id, fill='#505060')
        
        self._update_bindings()
    
    def _on_enter(self, event):
        if hasattr(self, 'rect') and self.status:
            self.canvas.itemconfig(self.rect, outline='#00e5ff', width=1.5)
            self.canvas.itemconfig(self.text_id, fill='#ffffff')
            self.canvas.config(cursor='hand2')
    
    def _on_leave(self, event):
        if hasattr(self, 'rect'):
            if self.status:
                self.canvas.itemconfig(self.rect, outline='#61dafb', width=1)
                self.canvas.itemconfig(self.text_id, fill='#90caf9')
                self.canvas.config(cursor='')
            else:
                self.canvas.itemconfig(self.rect, outline='#404050', width=1)
                self.canvas.itemconfig(self.text_id, fill='#505060')
    
    def _on_press(self, event):
        if hasattr(self, 'rect') and self.status:
            self.canvas.move(self.rect, 1, 1)
            self.canvas.move(self.text_id, 1, 1)
            self.canvas.itemconfig(self.rect, fill='#1e1f2e')
    
    def _on_release(self, event):
        if hasattr(self, 'rect') and self.status:
            self.canvas.move(self.rect, -1, -1)
            self.canvas.move(self.text_id, -1, -1)
            self.canvas.itemconfig(self.rect, fill='#2a2b41')
            if self.command:
                self.command()

class RoundedCheckbutton(tk.Frame):
    def __init__(self, master=None, **kw):
        self.text = kw.pop('text', '')
        self.command = kw.pop('command', None)
        self.variable = kw.pop('variable', tk.BooleanVar())
        
        self.btn_width = 150
        self.btn_height = 36
        
        super().__init__(master, width=self.btn_width, height=self.btn_height, **kw)
        self.config(bg=master.cget('bg'))
        self.pack_propagate(False)
        
        self.canvas = tk.Canvas(self, bg=self.cget('bg'), highlightthickness=0)
        self.canvas.place(x=0, y=0, width=self.btn_width, height=self.btn_height)
        
        self.after(1, self._draw_button)
        
        self.canvas.bind('<Enter>', self._on_enter)
        self.canvas.bind('<Leave>', self._on_leave)
        self.canvas.bind('<ButtonRelease-1>', self._on_release)
        
        self.variable.trace_add("write", lambda *args: self.update_appearance())
        
    def _draw_button(self):
        # Shadow
        self.shadow = self.canvas.rounded_rectangle(
            3, 3, self.btn_width - 1, self.btn_height - 1,
            fill='#1a1b2e', outline='', radius=18, steps=10
        )
        
        # Main button rectangle
        self.rect = self.canvas.rounded_rectangle(
            2, 2, self.btn_width - 2, self.btn_height - 2,
            width=1, radius=18, steps=10
        )
        
        # Button text
        self.text_id = self.canvas.create_text(
            self.btn_width // 2, self.btn_height // 2,
            text=self.text, font=('Segoe UI', 10), anchor='center'
        )
        
        self.update_appearance()
    
    def update_appearance(self):
        is_checked = self.variable.get()
        
        if is_checked:
            fill_color = '#61dafb'
            outline_color = '#00e5ff'
            text_color = '#ffffff'
        else:
            fill_color = '#2a2b41'
            outline_color = '#61dafb'
            text_color = '#90caf9'

        self.canvas.itemconfig(self.rect, fill=fill_color, outline=outline_color)
        self.canvas.itemconfig(self.text_id, fill=text_color)
    
    def _on_enter(self, event):
        self.canvas.config(cursor='hand2')
        if not self.variable.get():
            self.canvas.itemconfig(self.rect, outline='#00e5ff', width=1.5)
            self.canvas.itemconfig(self.text_id, fill='#ffffff')

    def _on_leave(self, event):
        self.canvas.config(cursor='')
        if not self.variable.get():
            self.canvas.itemconfig(self.rect, outline='#61dafb', width=1)
            self.canvas.itemconfig(self.text_id, fill='#90caf9')
    
    def _on_release(self, event):
        new_state = not self.variable.get()
        self.variable.set(new_state)
        
        if self.command:
            self.command()

if __name__ == "__main__":
    from rounded_geometry import rounded_rectangle

    tk.Canvas.rounded_rectangle = rounded_rectangle

    root = tk.Tk()
    root.title("Smooth Rounded Buttons")
    root.geometry("600x200")
    root.configure(bg="#2a2b41")
    
    button_container = tk.Frame(root, bg="#2a2b41")
    button_container.pack(expand=True)
    
    actions = [
        ("📤 Send Weights", lambda: print("Send Weights")),
        ("🖼 Send Image", lambda: print("Send Image")),
        ("🧠 Train Model", lambda: print("Train Model")),
    ]
    utilities = [
        ("🖼 View Gallery", lambda: print("View Gallery")),
        ("📊 Calculate parameters", lambda: print("Calculate parameters"))
    ]

    for i, (text, cmd) in enumerate(actions):
        btn = RoundedButton(button_container, text=text, command=cmd)
        btn.grid(row=0, column=i, padx=8, pady=5, sticky="ew")
        button_container.grid_columnconfigure(i, weight=1)

    for i, (text, cmd) in enumerate(utilities):
        btn = RoundedButton(button_container, text=text, command=cmd)
        btn.grid(row=1, column=i, padx=8, pady=5, sticky="ew")

    # # Auto-scroll checkbutton
    # auto_scroll_var = tk.BooleanVar(value=True)
    # auto_scroll_cb = RoundedCheckbutton(
    #     button_container,
    #     text="Auto-scroll ↓",
    #     variable=auto_scroll_var,
    #     command=lambda: print(f"Auto-scroll is {'ON' if auto_scroll_var.get() else 'OFF'}")
    # )
    # auto_scroll_cb.pack(side='left', padx=5)

    root.mainloop()
