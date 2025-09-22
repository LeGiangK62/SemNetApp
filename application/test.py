import tkinter as tk
from GUI.splash_screen_manager import SplashScreenManager
from federate_gui import FederatedGUI


if __name__ == "__main__":
    root = tk.Tk()
    app = FederatedGUI(root)
    
    splash_manager = SplashScreenManager(app)
    splash_manager.start()
    
    app.run()