import tkinter as tk
from tkinter import ttk

class SmoothScrolledText(tk.Frame):
    """Text widget with smooth scrolling and auto-hide scrollbar."""
    def __init__(self, parent, **kwargs):
        super().__init__(parent)
        self.configure(
            bg=kwargs.get('bg'), 
            relief='flat', 
            borderwidth=0, 
            highlightthickness=0
        )

        # Create text widget
        self.text = tk.Text(self, **kwargs)
        self.text.pack(side='left', fill='both', expand=True)

        # Create and initially hide scrollbar
        s = ttk.Style()
        s.theme_use('default')
        s.configure('TScrollbar', background='#2a2b41', troughcolor='#2a2b41', bordercolor='#2a2b41', lightcolor='#2a2b41', darkcolor='#2a2b41')
        s.map('TScrollbar', background=[('active', '#505060')])
        self.scrollbar = ttk.Scrollbar(self, orient='vertical', style='TScrollbar')
        self.scrollbar.pack(side='right', fill='y')
        
        # Link scrollbar and text widget
        self.text.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.configure(command=self.text.yview)

        # Bind events to show/hide scrollbar on hover
        self.bind('<Enter>', self._show_scrollbar)
        self.bind('<Leave>', self._hide_scrollbar)
        
        # Initially hide the scrollbar
        self._hide_scrollbar()
        
    def _show_scrollbar(self, event=None):
        self.scrollbar.pack(side='right', fill='y')

    def _hide_scrollbar(self, event=None):
        # Only hide if the mouse is not over the widget.
        if event is None:
            self.scrollbar.pack_forget()
        else:
            x, y = self.winfo_pointerx(), self.winfo_pointery()
            if not self.winfo_containing(x, y) == self:
                self.scrollbar.pack_forget()


# --- Main Application ---
if __name__ == "__main__":
    def _clear_logs():
        print("Logs have been cleared.")

    root = tk.Tk()
    root.title("Rounded Buttons with Icons")
    root.geometry("450x300")
    root.configure(bg="#2a2b41")
    
    # Text widget with border removed
    log_text = SmoothScrolledText(
        root,
        height=12,
        font=('Cascadia Code', 9),
        bg='#2a2b41',
        fg='#A0A6C4',
        relief='flat',
        wrap='word',
        state='disabled',
        borderwidth=0,
        highlightthickness=0  # This removes the focus border        
    )
    log_text.pack(expand=True, fill='both', padx=20, pady=10)
    
    # Example content for the log window
    log_text.text.config(state='normal')
    log_text.text.insert(tk.END, "System log initialized.\n")
    log_text.text.insert(tk.END, "Model loading complete.\n")
    log_text.text.insert(tk.END, "Waiting for image input...\n")
    log_text.text.config(state='disabled')

    root.mainloop()
