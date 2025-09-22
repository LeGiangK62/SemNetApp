import tkinter as tk
import threading
import time
import queue

class SplashScreenManager:
    def __init__(self, main_app_instance):
        self.main_app = main_app_instance
        self.root = self.main_app.root
        self.loading_queue = queue.Queue()
        self.setup_steps = [
            ("Setting environment...", self.main_app._setup_styles),
            ("Setting environment...", self.main_app._create_widgets),
            ("Initializing logging...", self.main_app._setup_logging),
            ("Starting background tasks...", self.main_app._start_background_tasks)
        ]
        self.total_steps = len(self.setup_steps)
        self.splash_root = None
        self.is_animating = True

    def start(self):
        self._create_splash_window()
        self._start_startup_thread()
        self._check_queue()
        self.splash_root.mainloop()

    def _create_splash_window(self):
        """Creates the Tkinter splash window with a loading animation."""
        self.splash_root = tk.Toplevel(self.root)
        self.splash_root.title("Loading...")
        self.splash_root.overrideredirect(True)
        self.splash_root.configure(bg="#2a2b41")
        
        # Add border
        border_frame = tk.Frame(self.splash_root, bg="#444", bd=1)
        border_frame.pack(fill='both', expand=True, padx=1, pady=1)
        
        inner_frame = tk.Frame(border_frame, bg="#2a2b41")
        inner_frame.pack(fill='both', expand=True)
        
        width, height = 400, 400
        screen_width = self.splash_root.winfo_screenwidth()
        screen_height = self.splash_root.winfo_screenheight()
        x = (screen_width - width) // 2
        y = (screen_height - height) // 2
        self.splash_root.geometry(f'{width}x{height}+{x}+{y}')
        
        title_label = tk.Label(inner_frame, text="Federated Learning GUI", 
                              font=('Helvetica', 18, 'bold'), 
                              bg="#2a2b41", fg="#A0A6C4")
        title_label.pack(pady=(30, 10))
        
        # Canvas for spinning animation
        self.canvas = tk.Canvas(inner_frame, width=50, height=50, 
                               bg="#2a2b41", highlightthickness=0)
        self.canvas.pack(pady=10)
        
        # Create arcs for spinner
        self.arc1 = self.canvas.create_arc(5, 5, 45, 45, start=0, extent=120,
                                          outline="#0078d4", width=4, style='arc')
        self.arc2 = self.canvas.create_arc(5, 5, 45, 45, start=180, extent=120,
                                          outline="#A0A6C4", width=4, style='arc')
        
        self.status_label = tk.Label(inner_frame, text="Starting...", 
                                    font=('Helvetica', 11, 'italic'),
                                    bg="#2a2b41", fg="#A0A6C4")
        self.status_label.pack(pady=10)
        
        self.percent_label = tk.Label(inner_frame, text="0%", 
                                     font=('Helvetica', 14, 'bold'),
                                     bg="#2a2b41", fg="#0078d4")
        self.percent_label.pack(pady=(10, 0))
        
        # Start animation
        self.rotation_angle = 0
        self._rotate_arcs()
    
    def _rotate_arcs(self):
        """Handles the rotation animation for the loading arcs."""
        if not self.is_animating:
            return
            
        self.rotation_angle = (self.rotation_angle + 10) % 360
        self.canvas.itemconfig(self.arc1, start=self.rotation_angle)
        self.canvas.itemconfig(self.arc2, start=self.rotation_angle + 180)
        
        if self.splash_root.winfo_exists():
            self.splash_root.after(30, self._rotate_arcs)  # Faster rotation

    def _start_startup_thread(self):
        """Starts the main app initialization in a new thread."""
        startup_thread = threading.Thread(target=self._run_startup_tasks)
        startup_thread.daemon = True
        startup_thread.start()

    def _run_startup_tasks(self):
        """Run setup tasks in background thread."""
        for i, (status_text, setup_func) in enumerate(self.setup_steps):
            # Send status update to main thread
            self.loading_queue.put(('update', status_text, i + 1))
            
            # Execute function in background thread
            setup_func()
            
            # Small delay to see the animation
            time.sleep(0.05)
        
        # Signal completion
        self.loading_queue.put(('complete',))

    def _check_queue(self):
        """Check queue for updates from startup thread."""
        try:
            while not self.loading_queue.empty():
                message = self.loading_queue.get_nowait()
                message_type = message[0]
                
                if message_type == 'update':
                    status_text = message[1]
                    step_number = message[2]
                    
                    # Update UI elements
                    self.status_label.config(text=status_text)
                    progress = int((step_number / self.total_steps) * 100)
                    self.percent_label.config(text=f"{progress}%")
                    
                elif message_type == 'complete':
                    # Stop animation
                    self.is_animating = False
                    
                    # Brief delay before closing
                    self.splash_root.after(500, self._finish_loading)
                    return
        
        except queue.Empty:
            pass
        
        # Continue checking
        if self.splash_root.winfo_exists():
            self.splash_root.after(50, self._check_queue)
    
    def _finish_loading(self):
        """Clean up splash and show main window."""
        self.splash_root.destroy()
        self.main_app.root.deiconify()
