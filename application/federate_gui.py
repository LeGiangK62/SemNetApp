#!/usr/bin/env python3
# Enhanced Federated Learning GUI with Smooth Animations
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import queue
from pathlib import Path
from typing import Optional, Dict, Any
import logging
import time
import math
import os
import sys
import traceback
from dataclasses import dataclass
from collections import deque

from GUI.media_button import MediaControl
from GUI.network_speed_monitor import NetworkSpeedMonitor
from GUI.rounded_button import RoundedButton, RoundedCheckbutton
from GUI.rounded_icon import RoundedIconButton
from GUI.rounded_geometry import rounded_rectangle
from GUI.smooth_scrolled_text import SmoothScrolledText
from GUI.smooth_progress_bar import SmoothProgressBar, AnimationState
from nr_sidelink_model import NRSideLinkRunner

tk.Canvas.rounded_rectangle = rounded_rectangle

# Import federated components (with fallback)
try:
    from federate_node import FederatedNode, FederatedNodeConfig, NetworkConfig, ModelConfig, ImageProcessorConfig
    DEMO_MODE = False
except ImportError as e:
    logging.basicConfig(filename='federate_gui.log', filemode='w', level=logging.ERROR)
    logger = logging.getLogger(__name__)
    logger.error(f"Failed to import federate_node: {e}")

    DEMO_MODE = True
    # class FederatedNode:
    #     def __init__(self, config): pass
    #     def start(self): pass
    #     def stop(self): pass
    #     def send_weights(self): return True
    #     def transfer_image(self): return True
    #     @property
    #     def is_running(self): return False
    #     @property
    #     def statistics(self): return {'weights_sent': 0, 'weights_received': 0, 'images_sent': 0, 'images_received': 0}
    # class FederatedNodeConfig: pass
    # class NetworkConfig: pass
    # class ModelConfig: pass
    # class ImageProcessorConfig: pass
    
@dataclass
class TabColor:
    def __init__(self):
        self.inactive_bg = "#2a2b41"
        self.active_bg = "#2a2b41"   # bright blue for active tab
        self.inactive_fg = "#E6E6F2"
        self.active_fg = "#E6E6F2"

class PulsingStatusIndicator(tk.Canvas):
    """Animated status indicator with smooth pulsing"""
    def __init__(self, parent, size=12, **kwargs):
        super().__init__(parent, width=size+4, height=size+4, highlightthickness=0, **kwargs)
        self.size = size
        self.center = (size+4) // 2
        
        # Create multiple circles for glow effect
        self.glow = self.create_oval(0, 0, size+4, size+4, fill='', outline='')
        self.outer = self.create_oval(1, 1, size+3, size+3, fill='', outline='')
        self.inner = self.create_oval(2, 2, size+2, size+2, fill='#ff4b4b', outline='')
        
        self.pulse_animation = AnimationState(speed=0.15)
        self.is_active = False
        self.current_color = '#ff4b4b'
        
    def set_status(self, active: bool, color: str = None):
        """Set status with smooth transition"""
        self.is_active = active
        if color:
            self.current_color = color
        else:
            self.current_color = '#107c10' if active else '#ff4b4b'
        
        self.itemconfig(self.inner, fill=self.current_color)
        
        if active:
            self._start_pulse()
        else:
            self.pulse_animation.target = 0
            self.itemconfig(self.glow, outline='', width=0)

    def _start_pulse(self):
        """Start pulsing animation"""
        if not self.is_active:
            return
            
        # Create smooth sine wave pulse
        self.pulse_animation.value = (math.sin(time.time() * 3) + 1) / 2
        
        # Apply glow effect
        opacity = int(self.pulse_animation.value * 50)
        glow_color = self._adjust_color_brightness(self.current_color, opacity)
        
        size = self.size + self.pulse_animation.value * 4
        offset = (self.size + 4 - size) / 2
        
        self.coords(self.glow, offset-2, offset-2, offset+size+2, offset+size+2)
        self.itemconfig(self.glow, outline=glow_color, width=2)
        
        self.after(33, self._start_pulse)  # ~30 FPS for smooth pulse
    
    def _adjust_color_brightness(self, color: str, amount: int) -> str:
        """Adjust color brightness for glow effect"""
        # Convert hex to RGB
        color = color.lstrip('#')
        r, g, b = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
        
        # Adjust brightness
        r = min(255, r + amount)
        g = min(255, g + amount)
        b = min(255, b + amount)
        
        return f'#{r:02x}{g:02x}{b:02x}'

class ModernTooltip:
    """Enhanced tooltip with fade animations"""
    def __init__(self, widget, text, delay=500):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.tip = None
        self.show_timer = None
        self.alpha = 0.0
        
        widget.bind("<Enter>", self._on_enter)
        widget.bind("<Leave>", self._on_leave)
        widget.bind("<ButtonPress>", self._on_leave)
    
    def _on_enter(self, event=None):
        """Schedule tooltip display"""
        self._cancel_timer()
        self.show_timer = self.widget.after(self.delay, self._show_tip)
    
    def _on_leave(self, event=None):
        """Hide tooltip with fade out"""
        self._cancel_timer()
        if self.tip:
            self._fade_out()
    
    def _cancel_timer(self):
        """Cancel scheduled show"""
        if self.show_timer:
            self.widget.after_cancel(self.show_timer)
            self.show_timer = None
    
    def _show_tip(self):
        """Show tooltip with fade in"""
        if self.tip or not self.text:
            return
            
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
        
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        
        # Modern tooltip style
        frame = tk.Frame(self.tip, bg='#2b2b2b', relief='solid', bd=1)
        frame.pack()
        
        label = tk.Label(frame, text=self.text, bg='#2b2b2b', fg='#E6E6F2',
                        font=('Arial UI', 9), padx=10, pady=6)
        label.pack()
        
        # Start with transparency
        self.tip.attributes('-alpha', 0.0)
        self.tip.attributes('-topmost', True)
        
        self._fade_in()
    
    def _fade_in(self):
        """Fade in animation"""
        if self.tip and self.alpha < 0.95:
            self.alpha += 0.1
            self.tip.attributes('-alpha', self.alpha)
            self.tip.after(20, self._fade_in)
    
    def _fade_out(self):
        """Fade out animation"""
        if self.tip and self.alpha > 0:
            self.alpha -= 0.15
            self.tip.attributes('-alpha', self.alpha)
            self.tip.after(20, self._fade_out)
        elif self.tip:
            self.tip.destroy()
            self.tip = None
            self.alpha = 0.0

class AnimatedButton(ttk.Button):
    """Button with hover animations"""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.bind('<Enter>', self._on_enter)
        self.bind('<Leave>', self._on_leave)
        
    def _on_enter(self, event):
        """Hover enter effect"""
        self.configure(cursor='hand2')
        
    def _on_leave(self, event):
        """Hover leave effect"""
        self.configure(cursor='')

class FederatedGUI:
    def __init__(self, root):
        self.root = root
        self.node = None
        self.log_queue = queue.Queue()
        self.stats_queue = queue.Queue()
        self.is_dark_mode = False
        self.log_buffer = deque(maxlen=1000)  # Limit log history
        self.stats_update_counter = 0
        self.start_time = None
        self._statistics_running = False  # Add this flag    
        
        self._setup_window()
        # self._setup_styles()
        # self._create_widgets()
        # self._setup_logging()
        # self._start_background_tasks()   
        self.node_thread = None  
        
        if DEMO_MODE:
            self.root.after(1000, lambda: self._log("Running in demo mode", "WARNING"))
    
    def _setup_window(self):
        """Setup main window with optimal sizing"""
        self.root.title("FL SemNet Node")
        
        # Get screen dimensions
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        # Calculate optimal window size (80% of screen, max 1200x800)
        window_width = min(int(screen_width), 900)
        window_height = min(int(screen_height), 1000)
        
        # Ensure minimum size for usability
        window_width = max(window_width, 900)
        window_height = max(window_height, 600)
        
        # Set window size
        self.root.geometry(f"{window_width}x{window_height}")
        self.root.minsize(900, 600)
        
        # Modern window styling
        self.root.configure(bg="#131321")
        
        # Center window on screen
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2  # Slightly higher for better ergonomics
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        
        # Smooth fade-in effect (faster)
        self.root.attributes('-alpha', 0.0)
        self.root.update_idletasks()
        self._fade_in_window()  # Faster fade-in
        
        # Create menu bar
        self._create_menubar()
        
        # Window close protocol
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        # Enable window resizing with aspect ratio hint
        self.root.resizable(True, True)
        
        # Set window icon if available
        try:
            self.root.iconbitmap(default='icon.ico')
        except:
            pass  # No icon file available
    
    def _fade_in_window(self, alpha=0.0):
        """Smooth window fade in"""
        if alpha < 1.0:
            alpha += 0.05
            self.root.attributes('-alpha', alpha)
            self.root.after(10, lambda: self._fade_in_window(alpha))
    
    def _create_menubar(self):
        """Create enhanced menu bar"""
        menubar = tk.Menu(self.root, bg='#131321', fg='#E6E6F2', 
                         font=('Arial UI', 9), relief='flat', bd=0)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0, bg='#131321', fg='#E6E6F2', 
                           font=('Arial UI', 9))
        file_menu.add_command(label="Export Logs...", command=self._export_logs,
                            accelerator="Ctrl+E")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_closing,
                            accelerator="Alt+F4")
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0, bg='#131321', fg='#E6E6F2', 
                           font=('Arial UI', 9))
        view_menu.add_command(label="Toggle Dark Mode", command=self._toggle_theme,
                            accelerator="Ctrl+D")
        view_menu.add_separator()
        view_menu.add_command(label="Clear Logs", command=self._clear_logs,
                            accelerator="Ctrl+L")
        view_menu.add_command(label="Refresh Stats", command=self._refresh_stats)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0, bg='#131321', fg='#E6E6F2', 
                            font=('Arial UI', 9))
        tools_menu.add_command(label="Network Diagnostics", command=self._show_diagnostics)
        tools_menu.add_command(label="Performance Monitor", command=self._show_performance)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0, bg='#131321', fg='#E6E6F2', 
                           font=('Arial UI', 9))
        help_menu.add_command(label="Documentation", command=self._show_docs)
        help_menu.add_command(label="About", command=self._show_about,
                            accelerator="F1")
        
        menubar.add_cascade(label="File", menu=file_menu)
        menubar.add_cascade(label="View", menu=view_menu)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        menubar.add_cascade(label="Help", menu=help_menu)
        
        self.root.config(menu=menubar)
        
        # Bind accelerators
        self.root.bind('<Control-e>', lambda e: self._export_logs())
        self.root.bind('<Control-d>', lambda e: self._toggle_theme())
        self.root.bind('<Control-l>', lambda e: self._clear_logs())
        self.root.bind('<F1>', lambda e: self._show_about())
    
    def _setup_styles(self):
        """Setup Windows 11 inspired styles with smooth transitions"""
        self.style = ttk.Style()
        
        # Apply initial theme
        self._apply_light_theme()
    
    def _apply_light_theme(self):
        """Apply Windows 11 light theme with enhanced styling"""
        colors = {
            'bg_primary': '#f3f3f3',
            'bg_secondary': '#E6E6F2',
            'bg_accent': '#f9f9f9',
            'fg_primary': '#323130',
            'fg_secondary': '#605e5c',
            'accent': '#2a2b41',
            'accent_hover': '#2a2b41',
            'success': '#107c10',
            'warning': '#ff8c00',
            'error': '#d13438'
        }
        
        self._apply_theme_colors(colors)
    
    def _apply_dark_theme(self):
        """Apply Windows 11 dark theme with enhanced styling"""
        colors = {
            'bg_primary': '#202020',
            'bg_secondary': '#2c2c2c',
            'bg_accent': '#383838',
            'fg_primary': '#E6E6F2',
            'fg_secondary': '#e1dfdd',
            'accent': '#2a2b41',
            'accent_hover': '#2a2b41',
            'success': '#70e000',
            'warning': '#ffc83d',
            'error': '#ff4343'
        }
        
        self._apply_theme_colors(colors)
    
    def _apply_theme_colors(self, colors):
        """Apply theme colors to all widgets"""

        # Frame styles
        self.style.configure('Card.TFrame',
                           background=colors['bg_secondary'],
                           relief='flat',
                           borderwidth=0)
        
        # Label styles
        self.style.configure('Title.TLabel',
                           background=colors['bg_primary'],
                           foreground=colors['fg_primary'],
                           font=('Arial UI Light', 32))
        
        self.style.configure('Heading.TLabel',
                           background=colors['bg_secondary'],
                           foreground=colors['fg_primary'],
                           font=('Arial UI Semibold', 13))
        
        self.style.configure('Body.TLabel',
                           background=colors['bg_secondary'],
                           foreground=colors['fg_secondary'],
                           font=('Arial UI', 10))
        
        # Button styles with hover effects
        self.style.configure('Accent.TButton',
                           background=colors['accent'],
                           foreground='white',
                           font=('Arial', 10, 'bold'),
                           padding=(20, 8),
                           relief='flat',
                           borderwidth=1, )
        
        self.style.map('Accent.TButton',
                      background=[('active', colors['accent_hover']),
                                ('pressed', colors['accent_hover'])])
        
        self.style.configure('Secondary.TButton',
                           background=colors['bg_accent'],
                           foreground=colors['fg_primary'],
                           font=('Arial UI', 10),
                           padding=(15, 6),
                           relief='flat',
                           borderwidth=1)
        
        # Entry and Combobox styles
        self.style.configure('Modern.TEntry',
                           fieldbackground=colors['bg_secondary'],
                           bordercolor=colors['bg_accent'],
                           borderwidth=1,
                           relief='solid',
                           font=('Arial UI', 10))
        
        self.style.configure('Modern.TCombobox',
                           fieldbackground=colors['bg_secondary'],
                           bordercolor=colors['bg_accent'],
                           font=('Arial UI', 10))

        # Update log text colors
        if hasattr(self, 'log_text'):
            bg = '#1e1e1e' if self.is_dark_mode else '#E6E6F2'
            fg = '#E6E6F2' if self.is_dark_mode else '#323130'
            self.log_text.text.configure(bg=bg, fg=fg, insertbackground=fg)
            
            # Update tag colors
            self.log_text.text.tag_configure('INFO', foreground=colors['success'])
            self.log_text.text.tag_configure('WARNING', foreground=colors['warning'])
            self.log_text.text.tag_configure('ERROR', foreground=colors['error'])
            self.log_text.text.tag_configure('DEBUG', foreground=colors['fg_secondary'])

    def _create_widgets(self):
        """Create all widgets with tabbed interface"""
        main_container = tk.Frame(self.root, bg='#131321')
        main_container.pack(fill='both', expand=True, padx=20, pady=20)
        
        self._create_custom_tabs(main_container)
        
        # Content frame with fixed size
        self.content_frame = tk.Frame(main_container, bg='#131321')
        self.content_frame.pack(fill='both', expand=True)
        
        # Create and place all frames (they stay in place, just change visibility)
        self.config_frame = tk.Frame(self.content_frame, bg='#131321')
        self.monitor_frame = tk.Frame(self.content_frame, bg='#131321')
        
        # Use place for instant switching
        self.config_frame.place(x=0, y=0, relwidth=1, relheight=1)
        self.monitor_frame.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Pre-create content
        self._create_config_section(self.config_frame)
        self._create_monitor_section(self.monitor_frame)
        
        # Show first tab
        self._show_config_tab()

        # Progress bar for overall activity
        self.activity_progress = SmoothProgressBar(self.monitor_frame, bg='#2a2b41')
        self.activity_progress.pack(fill='x')

    def activate_tab(self, tab_button):
        """Activate selected tab and update button colors"""
        tab_color = TabColor()
        
        # Reset all to inactive
        for btn in [self.config_tab_btn, self.monitor_tab_btn]:
            btn.configure(bg=tab_color.inactive_bg, fg=tab_color.inactive_fg)
        
        # Highlight selected tab
        tab_button.configure(bg=tab_color.active_bg, fg=tab_color.active_fg)

    def _create_custom_tabs(self, parent):
        """Create custom dark-themed tab bar"""
        tab_bar = tk.Frame(parent, bg='#25263c')
        tab_bar.pack(fill='x')
        tab_bar.pack_propagate(False)

        height = 60
        
        # Tab buttons container
        tabs_container = tk.Frame(tab_bar, bg='#25263c', height=height)
        tabs_container.grid(row=0, column=0, sticky='nsew')
        
        tab_color = TabColor()
        
        # Config tab button
        self.config_tab_btn = tk.Button(
            tabs_container,
            text="Builder",
            font=('Lato SemiBold', 13, 'bold'),
            bg=tab_color.inactive_bg,
            fg=tab_color.inactive_fg,
            activebackground="#5c5f61",
            activeforeground="#E6E6F2",
            borderwidth=0,
            relief="flat",
            highlightthickness=0,
            command=self._show_config_tab  # Fixed: removed lambda
        )
        self.config_tab_btn.grid(row=0, column=0, sticky='nsew')
        
        # Monitor tab button
        self.monitor_tab_btn = tk.Button(
            tabs_container,
            text="Progress",
            font=('Lato SemiBold', 13, 'bold'),
            bg=tab_color.inactive_bg,
            fg=tab_color.inactive_fg,
            activebackground="#5c5f61",
            activeforeground="#E6E6F2",
            borderwidth=0,
            relief="flat",
            highlightthickness=0,
            command=self._show_monitor_tab  # Fixed: correct function name
        )
        self.monitor_tab_btn.grid(row=0, column=1, sticky='nsew')

    def _show_config_tab(self):
        """Instant tab switch using lift()"""
        self.config_frame.lift()  # Bring to front instantly
        self.activate_tab(self.config_tab_btn)

    def _show_monitor_tab(self):
        """Instant tab switch using lift()"""
        self.monitor_frame.lift()  # Bring to front instantly
        self.activate_tab(self.monitor_tab_btn)    

    def _create_config_section(self, parent):
        """Create a configuration section without a canvas."""

        # Outer card container
        config_card = ttk.Frame(parent, style='Card.TFrame')
        config_card.pack(fill='x')
        
        # Main frame with a colored background to replace the canvas
        main_frame = tk.Frame(config_card, bg='#2a2b41', height=450)
        main_frame.pack(fill='both', expand=True)

        # Unified grid configuration for the entire content area
        main_frame.grid_columnconfigure(0, weight=1)  # Column for left labels
        main_frame.grid_columnconfigure(1, weight=1)  # Column for left inputs
        main_frame.grid_columnconfigure(2, weight=1)  # Column for right labels
        main_frame.grid_columnconfigure(3, weight=1)  # Column for right inputs

        # Add a title to the left column at the top (row 0)
        tk.Label(main_frame, text="Global Settings", font=('Arial', 12),
                 bg='#2a2b41', fg="#f0f0f0", anchor='w') \
            .grid(row=0, column=0, columnspan=2, sticky='w', padx=15, pady=(15, 5))

        # Add a title to the right column at the top (row 0)
        tk.Label(main_frame, text="Current Training", font=('Arial', 12),
                 bg='#2a2b41', fg="#f0f0f0", anchor='w') \
            .grid(row=0, column=2, columnspan=2, sticky='w', padx=15, pady=(15, 5))

        # Configurations split into two groups (unchanged)
        left_configs = [
            ("Node Role", "role_var", ["client", "server"], "client"),
            ("Training Mode", "training_var", ["manual", "auto"], "manual"),
            ("Device", "device_var", ["cpu", "cuda", "auto"], "cpu"),
            ("Channel Type", "channel_type_var", ["AWGN", "None"], "AWGN"),
            ("SNR", "snr_var", "32")
        ]
        right_configs = [
            ("Image Folder", "image_folder_var", "./images", "folder"),
            ("Model Config", "model_config_var", "./config/model.json", "file"),
            ("Model Checkpoint", "checkpoint_var", "./checkpoint/epoch_199.pkl", "file"),
            ("Learning Rate", "learning_rate_var", "0.0001"),
            ("Epochs", "epochs_var", "200")
        ]

        row_bg = "#2a2b41"
        # Fill left column
        for i, config in enumerate(left_configs):
            self._create_grid_row(main_frame, i + 1, 0, config, row_bg)

        # Fill right column
        for i, config in enumerate(right_configs):
            self._create_grid_row(main_frame, i + 1, 2, config, row_bg)

        tk.Label(main_frame, text="Network Settings", font=('Arial', 12),
            bg='#2a2b41', fg="#f0f0f0", anchor='w') \
            .grid(row=6, column=0, columnspan=2, sticky='w', padx=15, pady=(15, 5))

        network_configs = [
            ("Source IP", "src_ip_var", "10.0.1.X"),
            ("Source Port", "src_port_var", "9999"),
            ("Destination IP", "dst_ip_var", "10.0.1.X"),
            ("Destination Port", "dst_port_var", "9999"),
            ("Server IP", "server_ip_var", "10.0.1.1"),
            ("Server Port", "server_port_var", "9999"),
            ("RFSim Server IP", "rf_sim_ip_var", "10.125.68.142"),
            ("Simulation Mode", "sim_mode_var", ["True", "False"], "False"),
        ]

        for i, config in enumerate(network_configs):
            self._create_grid_row(main_frame, i + 7, 0, config, row_bg)

    def _create_grid_row(self, parent, row_index, column_offset, config, row_bg):
        """Creates a label and input pair within a grid."""

        # Label
        tk.Label(parent, text=config[0], font=('Arial', 11, 'bold'),
                 bg=row_bg, fg="#A0A6C4", anchor='e') \
            .grid(row=row_index, column=column_offset, sticky='e', padx=(15, 10), pady=15)
        
        # Value/Input Frame
        value_container = tk.Frame(parent, bg=row_bg)
        value_container.grid(row=row_index, column=column_offset + 1, sticky='ew', padx=(0, 15), pady=15)
        value_container.grid_columnconfigure(0, weight=1)

        # Case 1: Combobox
        if len(config) == 4 and isinstance(config[2], list):
            var = tk.StringVar(value=config[3])
            setattr(self, config[1], var)
            combo = ttk.Combobox(
                value_container,
                textvariable=var,
                values=config[2],
                state="readonly",
                font=('Arial', 10, 'bold'),
                width=10,
                style='TCombobox',
                background='#A0A6C4',
                foreground='#3c3d52'
            )
            combo.pack(side='left', fill='x', expand=True)

        # Case 2: Entry + Browse (file/folder)
        elif len(config) == 4 and config[3] in ("file", "folder"):
            var = tk.StringVar(value=config[2])
            setattr(self, config[1], var)
            entry = tk.Entry(value_container, textvariable=var,
                            font=('Arial', 10, 'bold'),
                            relief='flat', bg='#3c3d52',
                            fg='#A0A6C4', bd=0, insertbackground='#e0e0e0')
            entry.pack(side='left', fill='x', expand=True, padx=(0, 5))
            
            btn = tk.Label(value_container, text="📂", font=('Arial', 11),
                        bg='#3c3d52', fg='#909090', cursor='hand2')
            btn.pack(side='right')

            btn.bind('<Button-1>', lambda e, v=config[1], t=config[3]: self._browse_file(v, t))
            btn.bind('<Enter>', lambda e: btn.config(fg='#0078d4'))
            btn.bind('<Leave>', lambda e: btn.config(fg='#909090'))
        
        # Case 3: Plain Entry (IP, ports, interface, etc.)
        else:
            default_value = config[2]
            var = tk.StringVar(value=default_value)
            setattr(self, config[1], var)
            entry = tk.Entry(value_container, textvariable=var,
                            font=('Arial', 10, 'bold'),
                            relief='flat', bg='#3c3d52',
                            fg='#A0A6C4', bd=0, insertbackground='#e0e0e0')
            entry.pack(side='left', fill='x', expand=True)

    def _browse_file(self, var_name, input_type):
        """Browse for file or folder - fixed version"""
        var = getattr(self, f"{var_name}_var")

        if input_type == "folder":
            path = filedialog.askdirectory(title="Select Folder")
        else:
            filetypes = [("All files", "*.*")]
            if "config" in var_name:
                filetypes.insert(0, ("YAML files", "*.yaml"))
                filetypes.insert(0, ("JSON files", "*.json"))
            elif "checkpoint" in var_name:
                filetypes.insert(0, ("PyTorch files", "*.pth"))
                filetypes.insert(0, ("Pickle files", "*.pkl"))

            path = filedialog.askopenfilename(
                title="Select File", filetypes=filetypes)

        if path:
            var.set(path)
            if hasattr(self, "_log"):
                self._log(f"Selected {var_name}: {Path(path).name}")
    
    def _create_monitor_section(self, parent):
        """Create monitor tab content"""
        monitor_container = tk.Frame(parent, bg='#131321')
        monitor_container.pack(fill='both', expand=True)
        
        # Add control section
        self._create_control_section(monitor_container)
        
        # Add stats section
        self._create_stats_section(monitor_container)
        
        speed_container = tk.Frame(monitor_container, bg='#2a2b41', height=80)
        speed_container.pack(fill="x")
        
        # Add network monitors
        monitors = [
            ("Download", 0, "w", (100, 20)),  # (label, column, sticky, padx)
            ("Upload",   1, "e", (20, 100))
        ]

        self.monitors = {}  # store references if needed
        for text, col, sticky, padx in monitors:
            monitor = NetworkSpeedMonitor(speed_container, bg_color='#2a2b41', text=text)
            monitor.grid(row=0, column=col, sticky=sticky, padx=padx, pady=(0, 20))
            self.monitors[text.lower()] = monitor

        # Add log section
        self._create_log_section(monitor_container)

    def _create_control_section(self, parent):
        """Create control section with divided two-column layout"""
        control_card = ttk.Frame(parent, style='Card.TFrame')
        control_card.pack(fill='x')
        
        control_bar = tk.Frame(control_card, bg='#2a2b41', height=80, padx=15, pady=15)
        control_bar.pack(fill="x")

        # Configure 3 columns: left, separator, right
        control_bar.grid_columnconfigure(0, weight=7)
        control_bar.grid_columnconfigure(1, weight=0)  # separator fixed width
        control_bar.grid_columnconfigure(2, weight=3)

        # Left column: Buttons
        button_column = tk.Frame(control_bar, bg="#2a2b41")
        button_column.grid(row=0, column=0, sticky='nsew', padx=(20, 10), pady=8)

        button_container = tk.Frame(button_column, bg="#2a2b41")
        button_container.grid(row=0, column=0, sticky="w")

        # Media button
        self.media_btn = MediaControl(
            button_container,
            command_map={
                "Play": self._start_node,
                "Pause": self._stop_node
            },
            height=80, width=80  # keep it square
        )
        # self.media_btn.pack(side='left', padx=(0, 8))
        self.media_btn.grid(row=0, column=0, padx=(0, 8), sticky='nsew')

        mode_container = tk.Frame(button_container, bg="#2a2b41")
        mode_container.grid(row=0, column=1, sticky="w")

        self.mode_buttons = [
            ("📤 Send Weights", self._send_weight),
            ("🚀 Send Image", self._send_image),
            ("🧠 Train Model", self._train_model)
        ]

        self.utilities = [
            ("📂 View Gallery", self._view_gallery),
            ("📊 Metrics", self._compute_error)
        ]

        self.mode_btns = []
        for i, (text, cmd) in enumerate(self.mode_buttons):
            btn = RoundedButton(mode_container, text=text, command=cmd, status=False)
            btn.grid(row=0, column=i, padx=8, pady=5, sticky="ew")
            mode_container.grid_columnconfigure(i, weight=1)
            self.mode_btns.append(btn)

        self.ulit_btns = []
        for i, (text, cmd) in enumerate(self.utilities):
            btn = RoundedButton(mode_container, text=text, command=cmd, status=False)
            btn.grid(row=1, column=i, padx=8, pady=5, sticky="ew")
            self.ulit_btns.append(btn)

        # Right column: Status
        status_column = tk.Frame(control_bar, bg="#2a2b41")
        status_column.grid(row=0, column=2, sticky='nsew', padx=(10, 20), pady=8)

        status_container = tk.Frame(status_column, bg="#2a2b41")
        status_container.pack(expand=True, anchor='e')

        self.status_indicator = PulsingStatusIndicator(status_container, size=15)
        self.status_indicator.pack(side='left', padx=(0, 10))
        self.status_indicator.configure(bg='#2a2b41')

        status_text_frame = tk.Frame(status_container, bg='#2a2b41')
        status_text_frame.pack(side='left')

        self.status_label = tk.Label(status_text_frame, text="STOPPED",
                                    font=('Lato UI Semibold', 11),
                                    bg='#2a2b41', fg='#d13438')
        self.status_label.pack(anchor='w')

        self.status_detail = tk.Label(status_text_frame, text="Ready to start",
                                    font=('Arial UI', 9),
                                    bg='#2a2b41', fg='#A0A6C4')
        self.status_detail.pack(anchor='w')

        # Tooltips
        ModernTooltip(self.media_btn, "Start/Stop the federated learning node", delay=300)
        ModernTooltip(self.mode_btns[0], "Broadcast model weights to network", delay=300)
        ModernTooltip(self.mode_btns[1], "Transfer test images to other nodes", delay=300)
        ModernTooltip(self.mode_btns[2], "Execute training iteration", delay=300)
        ModernTooltip(self.ulit_btns[0], "View gallery of images", delay=300)
        ModernTooltip(self.ulit_btns[1], "Calculate MSE, PSNR, and SSIM value", delay=300)
        
    
    def _create_stats_section(self, parent):
        """Create beautiful statistics section with animations"""
        stats_card = ttk.Frame(parent, style='Card.TFrame')
        stats_card.pack(fill='x')      
        
        # Stats grid container
        stats_container = tk.Frame(stats_card, bg='#2a2b41')
        stats_container.pack(fill='both', expand=True)
        
        # Create animated stat cards
        self.stat_labels = {}
        stats = [
            ("↑", "Weights Sent", "weights_sent", "0", "#9370db", 'bold'),
            ("↑", "Images Sent", "images_sent", "0", "#9370db", 'bold'),
            ("⇆", "Training Rounds", "rounds", "0", "#ffc107", 'bold'),
            ("↓", "Weights Received", "weights_recv", "0", "#00b0ff", 'bold'),
            ("↓", "Images Received", "images_recv", "0", "#00b0ff", 'bold'),
            ("⏱", "Uptime", "uptime", "00:00:00", "#00CED1", 'normal')
        ]
        
        # Create 2x3 grid of stat cards
        for i, (icon, label, key, default, color, icon_style) in enumerate(stats):
            col = i % 3
            row = i // 3

            if col == 0:
                add_padx = 30
            else:
                add_padx = -10
            
            # Create stat card
            card = self._create_animated_stat_card(
                stats_container, icon, label, default, color, icon_style, key
            )
            card.grid(row=row + 1, column=col, padx=20 + add_padx, pady=4, sticky='nsew')
            
            # Configure grid weights
            stats_container.grid_columnconfigure(col, weight=1)

    def _create_animated_stat_card(self, parent, icon, label, default, color, icon_style, key):
        """Create an animated statistics card"""
        bg = "#2a2b41"

        # Card frame with hover effect
        card = tk.Frame(parent, bg=bg, relief='flat', bd=0, padx=12, pady=3, width=50, height=80)
        card.pack_propagate(False)  # Prevent shrinking to content size
        
        # Store original background for hover effect
        card.default_bg = bg

        # Top row: Icon and label on same line
        header_frame = tk.Frame(card, bg=bg)
        header_frame.pack(anchor='w', fill='x')
        
        # Icon
        icon_label = tk.Label(header_frame, text=icon, font=('Arial UI', 20, icon_style), 
                            bg=bg, fg=color)
        icon_label.pack(side='left', padx=(0, 8))  # side='left' for horizontal
        
        # Label (same line as icon)
        text_label = tk.Label(header_frame, text=label, font=('Arial UI', 12), 
                            bg=bg, fg='#A0A6C4')
        text_label.pack(side='left')  # side='left' keeps it on same line
        
        # Value below (larger, separate line)
        value_label = tk.Label(card, text=default, font=('Arial UI Semibold', 16), 
                            bg=bg, fg='#A0A6C4')
        value_label.pack(side='left')
        
        # Store reference
        self.stat_labels[key] = value_label
        
        # Hover effects
        def on_enter(e):
            card.config(bg=bg)
            for widget in card.winfo_children():
                widget.config(bg=bg)
            # Pulse icon
            icon_label.config(font=('Arial UI', 24, icon_style))
        
        def on_leave(e):
            card.config(bg=bg)
            for widget in card.winfo_children():
                widget.config(bg=bg)
            icon_label.config(font=('Arial UI', 18, icon_style))
        
        card.bind('<Enter>', on_enter)
        card.bind('<Leave>', on_leave)
        
        # Bind hover to all children
        for widget in card.winfo_children():
            widget.bind('<Enter>', on_enter)
            widget.bind('<Leave>', on_leave) 
        
        return card
        
    def _increment_stat(self, stat_key):
        """Increment a stat with animation"""
        if stat_key in self.stat_labels:
            current = self.stat_labels[stat_key].cget("text")
            try:
                value = int(current) + 1
                self.stat_labels[stat_key].config(text=str(value))
            except:
                pass

    def _start_statistics_monitoring(self):
        """Start monitoring statistics from the node"""
        self._statistics_running = True
        self._update_statistics_from_node()

    def _stop_statistics_monitoring(self):
        """Stop statistics monitoring"""
        self._statistics_running = False

    def _update_statistics_from_node(self):
        """Update statistics from the actual node"""
        if not self._statistics_running:
            return
            
        if self.node and not DEMO_MODE:
            try:
                # Get statistics from the node
                stats = self.node.statistics
                
                # Debug logging to see what we're getting
                # self._log(f"Node stats: {stats}", "DEBUG")
                
                # Map node statistics to GUI display labels with error handling
                stat_mappings = {
                    # Node key -> GUI label key
                    'weights_sent': 'weights_sent',
                    'weights_received': 'weights_recv',  # Note the difference
                    'weights_recv': 'weights_recv',      # Handle both variants
                    'images_sent': 'images_sent', 
                    'images_received': 'images_recv',    # Note the difference
                    'images_recv': 'images_recv',        # Handle both variants
                    'training_rounds': 'rounds',
                    'rounds': 'rounds'                   # Handle both variants
                }
                
                # Update the displayed statistics
                for node_key, gui_key in stat_mappings.items():
                    if node_key in stats and gui_key in self.stat_labels:
                        try:
                            value = stats[node_key]
                            current_text = self.stat_labels[gui_key].cget("text")
                            
                            # Only update if value changed to avoid unnecessary redraws
                            if str(value) != current_text:
                                self.stat_labels[gui_key].config(text=str(value))
                                
                                # Log significant changes
                                if node_key in ['weights_received', 'weights_recv', 'images_received', 'images_recv']:
                                    if int(value) > 0 and current_text == "0":
                                        packet_type = "weights" if "weights" in node_key else "images"
                                        self._log(f"First {packet_type} received - statistics updated", "INFO")
                                        
                        except (ValueError, tk.TclError) as e:
                            self._log(f"Error updating stat {gui_key}: {e}", "DEBUG")
                
                # Update network speed displays if there's new data
                self._check_and_update_speeds()
                
            except Exception as e:
                self._log(f"Error updating statistics: {e}", "ERROR")
                import traceback
                self._log(f"Statistics error traceback: {traceback.format_exc()}", "DEBUG")
        
        # Schedule next update
        if self._statistics_running:
            self.root.after(2000, self._update_statistics_from_node)

    def _check_and_update_speeds(self):
        """Check for speed updates and display them"""
        if not self.node:
            return
            
        try:
            # Check for upload activity
            if self.upload_data_mb > 0:
                self.monitors["upload"].show_speed(
                    self.upload_data_mb / (1024*1024),  # Convert to MB
                    self.upload_duration
                )
            
            # Check for download activity
            download_data, download_duration = self.node.get_download_speed()
            if download_data > 0:
                self.monitors["download"].show_speed(
                    download_data / (1024*1024),  # Convert to MB
                    download_duration
                )
                    
        except Exception as e:
            self._log(f"Error updating speeds: {e}", "DEBUG")
    
    def _create_log_section(self, parent):
        """Create log section with smooth scrolling and filtering"""
        log_card = ttk.Frame(parent, style='Card.TFrame')
        log_card.pack(fill='both', expand=None)
        
        main_frame = tk.Frame(log_card, bg='#2a2b41')
        main_frame.pack(fill='both', expand=None)
        
        # Enhanced log text
        self.log_text = SmoothScrolledText(
            main_frame,
            width=70,
            height=10,
            font=('Lato Code', 10),
            bg='#2a2b41',
            fg='#A0A6C4',
            relief='flat',
            wrap='word',
            state='disabled',
            borderwidth=0,
            highlightthickness=0  # This removes the focus border
        )
        self.log_text.grid(row=0, column=0, sticky='ne', padx=(150, 0))

        # Log scrollbar
        log_scrollbar = tk.Frame(main_frame, bg='#2a2b41')
        log_scrollbar.grid(row=0, column=1, sticky='nw')

        # Clear button
        clear_btn = RoundedIconButton(
            log_scrollbar,
            icon="⟳",
            command=self._clear_logs
        )
        clear_btn.grid(row=0, column=0, sticky='sw', padx=(15, 0))
        
        # Auto-scroll checkbox
        self.auto_scroll_var = tk.BooleanVar(value=True)
        auto_scroll_btn = RoundedIconButton(
            log_scrollbar,
            icon="⤓",
            command=self._auto_scroll
        )
        auto_scroll_btn.grid(row=1, column=0, sticky='sw', padx=(15, 0))

        ModernTooltip(clear_btn, "Clear logs", delay=300)
        ModernTooltip(auto_scroll_btn, "Auto-scroll logs", delay=300)
        
        # Configure log tags
        self.log_text.text.tag_configure('INFO', foreground='#107c10')
        self.log_text.text.tag_configure('WARNING', foreground='#ff8c00')
        self.log_text.text.tag_configure('ERROR', foreground='#d13438')
        self.log_text.text.tag_configure('DEBUG', foreground='#605e5c')
        self.log_text.text.tag_configure('timestamp', foreground='#8a8886')

    def _browse_file(self, var_name, input_type):
        """Browse for file or folder with animation feedback"""
        var = getattr(self, f"{var_name}_var")
        
        if input_type == "folder":
            path = filedialog.askdirectory(title="Select Folder")
        else:
            filetypes = [("All files", "*.*")]
            if "config" in var_name:
                filetypes.insert(0, ("YAML files", "*.yaml"))
            elif "checkpoint" in var_name:
                filetypes.insert(0, ("PyTorch files", "*.pth"))
            
            path = filedialog.askopenfilename(title="Select File", filetypes=filetypes)
        
        if path:
            var.set(path)
            self._log(f"Selected {var_name}: {Path(path).name}")
            # Brief progress animation
            self.activity_progress.set_progress(0.3)
            self.root.after(500, lambda: self.activity_progress.set_progress(0))
    
    def _start_node(self):
        """Start node with smooth transition"""
        try:
            # Show activity
            self.activity_progress.set_progress(0.5)
            
            if DEMO_MODE:
                self._set_running(True)
                self._log("Node started in demo mode", "INFO")
                self._start_demo_simulation()
                return
            
            # Validate configuration
            if not self._validate_config():
                self.activity_progress.set_progress(0)
                return
            
            # Create node configuration
            config = self._create_node_config()

            # Initialize and start NR-SideLink
            self.nr_sidelink = NRSideLinkRunner(
                repo_path='../FL-SemNet/',
                role=config.role,
                ue_id=int(config.network.src_ip.split('.')[-1]) - 1,
                server_ip=self.rf_sim_ip_var.get(),
                server_port=4048
            )
            self._log("Starting 5G NR-SideLink...", "INFO")
            self.nr_sidelink.run_simulations(snr=float(self.snr_var.get()))
            
            # Create and start node in background
            self.node = FederatedNode(config)
            
            self.node_thread = threading.Thread(target=self._run_node, daemon=True)
            self.node_thread.start()
            
            self._set_running(True)
            self._log("Federated node started successfully", "INFO")
            
        except Exception as e:
            self.activity_progress.set_progress(0)
            messagebox.showerror("Error", f"Failed to start node: {e}")
            self._log(f"Failed to start node: {e}", "ERROR")
    
    def _stop_node(self):
        """Stop node with smooth transition"""
        self.activity_progress.set_progress(0.3)
        
        if DEMO_MODE:
            self._set_running(False)
            self._log("Demo node stopped", "INFO")
            self.activity_progress.set_progress(0)
            return
        
        if self.node:
            threading.Thread(target=self._stop_node_thread, daemon=True).start()

    def _validate_config(self):
        """Validate configuration with user feedback"""
        if not DEMO_MODE:
            if not Path(self.model_config_var.get()).exists():
                messagebox.showerror("Error", "Model config file not found")
                return False
            if not Path(self.checkpoint_var.get()).exists():
                messagebox.showerror("Error", "Checkpoint file not found")
                return False
        
        Path(self.image_folder_var.get()).mkdir(parents=True, exist_ok=True)
        return True
    
    def _create_node_config(self):
        """Create node configuration object"""
        src_ip, dst_ip, sim_mode = (
            ("127.0.0.1", "127.0.0.1", True)
            if self.sim_mode_var.get() == 'True'
            else (self.src_ip_var.get(), self.dst_ip_var.get(), False)
        )

        return FederatedNodeConfig(
            role=self.role_var.get(),
            training_mode=self.training_var.get(),
            image_folder=self.image_folder_var.get(),
            interactive_mode=False,
            snr=float(self.snr_var.get()),
            network=NetworkConfig(
                src_ip=src_ip,
                src_port=int(self.src_port_var.get()),
                dst_ip=dst_ip,
                dst_port=int(self.dst_port_var.get()),
                server_ip=self.server_ip_var.get(),
                server_port=int(self.server_port_var.get()),
                role=self.role_var.get(),
                sim_mode=sim_mode
            ),
            model=ModelConfig(
                config_path=self.model_config_var.get(),
                checkpoint_path=self.checkpoint_var.get(),
                device=self.device_var.get()
            ),
            image_processor=ImageProcessorConfig(
                # image_folder=Path(self.image_folder_var.get()) / "send_images",
                image_folder = None
            )
        )
    
    def _run_node(self):
        """Run node in background thread"""
        try:
            self.node.start()
            if hasattr(self.node, "wait"):
                self.node.wait()
        except Exception as e:
            self.root.after(0, lambda: self._handle_node_error(e))
    
    def _handle_node_error(self, error):
        """Handle node errors gracefully"""
        self._log(f"Node error: {error}", "ERROR")
        self._set_running(False)
        self.activity_progress.set_progress(0)
    
    def _stop_node_thread(self):
        """Stop node in background"""
        try:
            # Stop the NR-SideLink process
            if hasattr(self, 'nr_sidelink'):
                try:
                    self._log("Stopping 5G NR-SideLink...", "INFO")
                    self.nr_sidelink.stop()
                except Exception as e:
                    self._log(f"Error stopping NR-SideLink: {e}", "ERROR")
            
            # Stop the federated node
            if self.node:
                self.node.stop()
            
            # Wait for the thread to terminate
            if self.node_thread:
                self.node_thread.join(timeout=1)

            self.root.after(0, lambda: self._on_node_stopped())
        except Exception as e:
            self.root.after(0, lambda: self._log(f"Error stopping node: {e}", "ERROR"))
    
    def _on_node_stopped(self):
        """Handle node stopped event"""
        self._set_running(False)
        self._log("Node stopped successfully", "INFO")
        self.activity_progress.set_progress(0)
        
        # Add these lines to reset the state
        self.node = None
        self.node_thread = None
    
    def _send_weight(self):
        """Send weights with progress feedback"""
        self._execute_action("Sending weights", self._send_weight_action)
    
    def _send_image(self):
        """Send image with progress feedback"""
        self._execute_action("Sending image", self._send_image_action)
    
    def _train_model(self):
        """Execute training iteration"""
        self._execute_action("Training model", self._train_model_action)

    def _view_gallery(self):
        """Execute view gallery"""
        self._execute_action("View gallery", self._show_image_action)        
    
    def _compute_error(self):
        self._execute_action("Calculate parameters", self._show_error)         
    
    def _execute_action(self, action_name, action_func):
        """Execute action with progress animation"""
        self.activity_progress.set_progress(0.7)
        self._log(f"{action_name}...", "INFO")
        
        threading.Thread(target=lambda: self._run_action(action_name, action_func),
                        daemon=True).start()
    
    def _run_action(self, action_name, action_func):
        """Run action in background"""
        try:
            success = action_func()
            status = "completed" if success else "failed"
            level = "INFO" if success else "ERROR"
            self.root.after(0, lambda: self._on_action_complete(action_name, status, level))
        except Exception as e:
            self.root.after(0, lambda: self._on_action_complete(action_name, f"error: {e}", "ERROR"))
    
    def _on_action_complete(self, action_name, status, level):
        """Handle action completion with proper statistics update"""
        self._log(f"{action_name} {status}", level)
        self.activity_progress.set_progress(1.0)
        self.root.after(1000, lambda: self.activity_progress.set_progress(0))
        
        # Update statistics based on action
        if status == "completed":
            if "weight" in action_name.lower():
                if "send" in action_name.lower():
                    self._increment_stat("weights_sent")
                    # Update upload speed display
                    if self.upload_data_mb > 0:
                        self.monitors["upload"].show_speed(self.upload_data_mb, self.upload_duration)
                        self.upload_data_mb = 0.0
                else:  # received
                    self._increment_stat("weights_recv")
                    
            elif "image" in action_name.lower():
                if "send" in action_name.lower():
                    self._increment_stat("images_sent")
                    # Update upload speed display
                    if self.upload_data_mb > 0:
                        self.monitors["upload"].show_speed(self.upload_data_mb, self.upload_duration)
                        self.upload_data_mb = 0.0
                else:  # received
                    self._increment_stat("images_recv")
    
    def _send_weight_action(self):
        """Actual weight sending logic with speed tracking"""
        if DEMO_MODE:
            time.sleep(1)  # Simulate network delay
            return True
        
        start_time = time.time()
        status, byte_count = self.node.send_weights() if self.node else (False, 0)
        
        # Track upload stats for speed display
        self.upload_duration = time.time() - start_time
        self.upload_data_mb = byte_count / (1024*1024)

        return status
    
    def _send_image_action(self):
        """Actual image sending logic with speed tracking"""
        if DEMO_MODE:
            time.sleep(0.8)  # Simulate transfer
            return True
        
        start_time = time.time()
        status, byte_count = self.node.transfer_image() if self.node else (False, 0)

        # Track upload stats for speed display
        self.upload_duration = time.time() - start_time
        self.upload_data_mb = byte_count / (1024*1024)
        
        return status
    
    def _train_model_action(self):
        """Actual training logic"""
        if DEMO_MODE:
            time.sleep(2)  # Simulate training
            self._increment_stat("rounds")
            return True
        # Add actual training logic here
        return True
    
    def _show_image_action(self):
        """Show both received and transferred images in separate figures"""
        if DEMO_MODE:
            time.sleep(0.8)  # Simulate transfer
            return True

        self.node._cmd_show_both()
        return True
        

    def _show_error(self):
        """Calculating all image quality metrics..."""

        result = self.node._cmd_error_check()

        # Extract all available metrics
        mse_value = result['avg_psnr']
        psnr_value = result['avg_ssim']
        ssim_value = result['avg_mse']
        mae_value = result['avg_mae']
        rmse_value = result['avg_rmse']
        hist_corr = result['avg_histogram_correlation']
        edge_sim = result['avg_edge_similarity']

        # result_window.mainloop()
        result_window = tk.Toplevel()
        result_window.title("Image Quality Metrics")
        result_window.geometry("600x450")
        result_window.minsize(600, 450)
        result_window.configure(bg="#eef2f7")

        title_label = tk.Label(
            result_window,
            text="📊 Image Quality Metrics",
            font=("Segoe UI", 14, "bold"),
            bg="#eef2f7",
            fg="#1a3c60",
            wraplength=560,
            justify="center"
        )
        title_label.pack(pady=(20, 10))

        frame = ttk.Frame(result_window, padding=20)
        frame.pack(pady=10, fill="x", expand=True)

        style = ttk.Style()
        style.configure("TLabel", font=("Segoe UI", 12))
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))

        # Basic Error Metrics Section
        ttk.Label(frame, text="📉 Error Metrics:", style="Section.TLabel").pack(anchor="w", pady=(5, 5))
        ttk.Label(frame, text=f"  •  MSE   :  {mse_value:.4f}").pack(anchor="w", pady=2, padx=10)
        ttk.Label(frame, text=f"  •  MAE   :  {mae_value:.4f}").pack(anchor="w", pady=2, padx=10)
        ttk.Label(frame, text=f"  •  RMSE  :  {rmse_value:.4f}").pack(anchor="w", pady=2, padx=10)

        ttk.Separator(frame, orient="horizontal").pack(fill="x", pady=10)

        # Quality Metrics Section
        ttk.Label(frame, text="📈 Quality Metrics:", style="Section.TLabel").pack(anchor="w", pady=(5, 5))
        ttk.Label(frame, text=f"  •  PSNR  :  {psnr_value:.2f} dB").pack(anchor="w", pady=2, padx=10)
        ttk.Label(frame, text=f"  •  SSIM  :  {ssim_value:.4f}").pack(anchor="w", pady=2, padx=10)

        ttk.Separator(frame, orient="horizontal").pack(fill="x", pady=10)

        # Advanced Metrics Section
        ttk.Label(frame, text="🔬 Advanced Metrics:", style="Section.TLabel").pack(anchor="w", pady=(5, 5))
        if hist_corr is not None:
            ttk.Label(frame, text=f"  •  Histogram Correlation  :  {hist_corr:.4f}").pack(anchor="w", pady=2, padx=10)
        if edge_sim is not None:
            ttk.Label(frame, text=f"  •  Edge Similarity         :  {edge_sim:.4f}").pack(anchor="w", pady=2, padx=10)

        # close_btn = ttk.Button(result_window, text="Close", command=result_window.destroy)
        # close_btn.pack(pady=10)

        result_window.update_idletasks()
        w = result_window.winfo_width()
        h = result_window.winfo_height()
        x = (result_window.winfo_screenwidth() // 2) - (w // 2)
        y = (result_window.winfo_screenheight() // 2) - (h // 2)
        result_window.geometry(f"+{x}+{y}")

        return True

    
    def _set_running(self, running):
        """Update UI state with smooth transitions"""
        first = self.role_var.get()[0].upper()
        text = first + self.role_var.get()[1:]

        if running:
            for btn in self.mode_btns:
                btn.set_status(True)

            for btn in self.ulit_btns:
                btn.set_status(True)

            self.status_label.config(
                text=text+" Running", 
                fg="#107c10",
                font=('Lato UI', 11)
            )
            self.status_indicator.set_status(True, '#107c10')
            self.status_detail.config(text="ON")

            # Start uptime counter
            self.start_time = time.time()
            self._update_uptime()
            
            # Initialize speed monitoring (don't start continuous updates yet)
            self.upload_data_mb = 0.0
            self.upload_duration = 0.0
            
            # Start statistics monitoring
            self._start_statistics_monitoring()
            
            # Activity animation
            self.activity_progress.set_progress(1.0)
            self.root.after(0, lambda: self.activity_progress.set_progress(0))
        else:
            for btn in self.mode_btns:
                btn.set_status(False)

            for btn in self.ulit_btns:
                btn.set_status(False)

            self.status_label.config(
                text=text+" Stopped", 
                fg="#d13438",
                font=('Lato UI', 11)
            )
            self.status_indicator.set_status(False, '#d13438')
            self.status_detail.config(text="OFF")
            self.start_time = None
    
            # Stop statistics monitoring
            self._stop_statistics_monitoring()
    
    def _update_uptime(self):
        """Update uptime display"""
        if self.start_time:
            elapsed = int(time.time() - self.start_time)
            hours = elapsed // 3600
            minutes = (elapsed % 3600) // 60
            seconds = elapsed % 60
            uptime_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            
            if "uptime" in self.stat_labels:
                self.stat_labels["uptime"].config(text=uptime_str)
            
        # Only schedule next update if still running
        if self.start_time is not None:
            self.root.after(2000, self._update_uptime)

    def _log(self, message, level="INFO"):
        """Add log message with timestamp and level"""
        timestamp = time.strftime("%H:%M:%S")
        
        # Add to buffer
        self.log_buffer.append((timestamp, level, message))
        
        # Display in log widget
        self.log_text.text.config(state='normal')
        
        # Insert timestamp
        self.log_text.text.insert(tk.END, f"[{timestamp}] ", 'timestamp')
        
        # Insert level
        level_text = f"[{level:7}] "
        self.log_text.text.insert(tk.END, level_text, level)
        
        # Insert message
        self.log_text.text.insert(tk.END, f"{message}\n")
        
        if self.auto_scroll_var.get():
            self.log_text.text.see(tk.END)
        
        self.log_text.text.config(state='disabled')
    
    def _clear_logs(self):
        """Clear log display with animation"""
        self.log_buffer.clear()
        self.log_text.text.config(state='normal')
        self.log_text.text.delete(1.0, tk.END)
        self.log_text.text.config(state='disabled')
        self._log("Logs cleared", "INFO")

    def _auto_scroll(self):
        self.auto_scroll_var.set(not self.auto_scroll_var.get())
        self._log(f"Auto scroll {'enabled' if self.auto_scroll_var.get() else 'disabled'}", "INFO")
    
    def _refresh_stats(self):
        """Refresh statistics display"""
        self._log("Statistics refreshed", "INFO")
        # Add actual stats refresh logic here
    
    def _toggle_theme(self):
        """Toggle between light and dark themes with smooth transition"""
        self.is_dark_mode = not self.is_dark_mode
        
        # Fade out effect
        self.root.attributes('-alpha', 0.95)
        
        if self.is_dark_mode:
            self._apply_dark_theme()
            self._log("Switched to dark theme", "INFO")
        else:
            self._apply_light_theme()
            self._log("Switched to light theme", "INFO")
        
        # Fade in effect
        self.root.after(50, lambda: self.root.attributes('-alpha', 1.0))
    
    def _export_logs(self):
        """Export logs to file"""
        filename = filedialog.asksaveasfilename(
            title="Export Logs",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("Log files", "*.log"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'w') as f:
                    for timestamp, level, message in self.log_buffer:
                        f.write(f"[{timestamp}] [{level:7}] {message}\n")
                self._log(f"Logs exported to {Path(filename).name}", "INFO")
            except Exception as e:
                self._log(f"Failed to export logs: {e}", "ERROR")
    
    def _show_diagnostics(self):
        """Show network diagnostics window"""
        diag_window = tk.Toplevel(self.root)
        diag_window.title("Network Diagnostics")
        diag_window.geometry("500x400")
        
        # Add diagnostics content
        ttk.Label(diag_window, text="Network Diagnostics", style='Heading.TLabel').pack(pady=20)
        
        info = [
            "Node Status: " + ("Running" if self.start_time else "Stopped"),
            "Role: " + self.role_var.get(),
            "Device: " + self.device_var.get(),
            "Training Mode: " + self.training_var.get()
        ]
        
        for item in info:
            ttk.Label(diag_window, text=item, style='Body.TLabel').pack(pady=5)
    
    def _show_performance(self):
        """Show performance monitor"""
        self._log("Performance monitor opened", "INFO")
        # Add performance monitoring window here
    
    def _show_docs(self):
        """Show documentation"""
        self._log("Opening documentation...", "INFO")
        # Add documentation viewer here
    
    def _show_about(self):
        """Show about dialog with animation"""
        about = tk.Toplevel(self.root)
        about.title("About")
        about.geometry("450x350")
        about.resizable(False, False)
        
        # Center the window
        about.transient(self.root)
        about.grab_set()
        
        # Fade in effect
        about.attributes('-alpha', 0.0)
        self._fade_in_window_generic(about)
        
        # Content
        content = ttk.Frame(about, padding=30)
        content.pack(fill='both', expand=True)
        
        ttk.Label(content, text="FL Semantic Network Node",
                 font=('Arial UI Semibold', 16)).pack(pady=(0, 10))
        
        ttk.Label(content, text="Version 2.0.0",
                 font=('Arial UI', 10), foreground='#605e5c').pack()
        
        about_text = """
A modern distributed FL platform integrating 
NR-5G technologies.

Features:
    • Distributed model training
    • Real-time NR-5G sidelink stack  
    • Advanced logging system
    • Smooth animations and transitions
    • Dark theme support
    • Performance monitoring

© 2025 Federated Learning Systems
        """
        
        text_label = ttk.Label(content, text=about_text,
                             font=('Arial UI', 10), justify='left')
        text_label.pack(fill='both', expand=True)
    
    def _fade_in_window_generic(self, window, alpha=0.0):
        """Generic fade in for toplevel windows"""
        if alpha < 1.0:
            alpha += 0.1
            window.attributes('-alpha', alpha)
            window.after(20, lambda: self._fade_in_window_generic(window, alpha))
    
    def _start_demo_simulation(self):
        """Start demo simulation for testing"""
        if DEMO_MODE and self.start_time:
            # Simulate random events
            import random
            
            if random.random() > 0.7:
                self._log(f"Received weights from node_{random.randint(1, 5)}", "INFO")
                self._increment_stat("weights_recv")
            
            if random.random() > 0.8:
                self._log(f"Image received from node_{random.randint(1, 5)}", "INFO")
                self._increment_stat("images_recv")
            
            if random.random() > 0.9:
                self._log("Training round completed", "INFO")
                self._increment_stat("rounds")
            
            # Continue simulation
            self.root.after(3000, self._start_demo_simulation)
    
    def _setup_logging(self):
        """Setup logging system"""
        # Configure root logger
        logging.basicConfig(level=logging.INFO)
        
        # Create custom handler
        class GUILogHandler(logging.Handler):
            def __init__(self, gui):
                super().__init__()
                self.gui = gui
                
            def emit(self, record):
                level = record.levelname
                message = self.format(record)
                self.gui.root.after(0, lambda: self.gui._log(message, level))
        
        # Add handler
        handler = GUILogHandler(self)
        handler.setFormatter(logging.Formatter('%(message)s'))
        logging.getLogger().addHandler(handler)
    
    def _start_background_tasks(self):
        """Start background tasks for smooth operation"""
        # No additional background tasks needed now
        pass
    
    def _on_closing(self):
        """Handle window closing with fade out"""
        if self.start_time:
            result = messagebox.askyesno("Confirm Exit",
                                        "The node is still running. Stop and exit?")
            if not result:
                return
            
        # Fade out effect
        self._stop_node()
        self.root.after(1800, self._fade_out_and_close)
    
    def _fade_out_and_close(self, alpha=1.0):
        """Smooth fade out before closing"""
        if alpha > 0:
            alpha -= 0.1
            self.root.attributes('-alpha', alpha)
            self.root.after(20, lambda: self._fade_out_and_close(alpha))
        else:
            if self.node and not DEMO_MODE:
                try:
                    self.node.stop()
                except:
                    pass
            self.root.destroy()
    
    def run(self):
        """Run the application"""
        if DEMO_MODE:
            self._log("Running in demo mode - federated components not found", "WARNING")
        
        # Start main loop
        self.root.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    app = FederatedGUI(root)
    app.run()
