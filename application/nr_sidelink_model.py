import subprocess
import time

class NRSideLinkRunner:
    """
    Manages the configuration and execution of the 5G stack "nr-uesoftmodem" 
    simulator for side-link (SL) operations in server and client modes.
    """

    def __init__(self, 
                 repo_path: str,
                 role: str,
                 ue_id: int,
                 server_ip: str,
                 server_port: int):
        
        # Application and Network Configuration
        self.role = role.lower()
        self.ue_id = ue_id

        self.APP_PATH = repo_path + 'cmake_targets/ran_build/build/nr-uesoftmodem'
        self.SERVER_IP = server_ip
        self.SERVER_PORT = str(server_port)
        
        # Configuration File Paths
        config_path = repo_path + 'targets/PROJECTS/NR-SIDELINK/CONF/'
        if self.role == 'server':
            self.MAIN_CONF_PATH = config_path + 'sl_sync_ref.conf'
        else:
            self.MAIN_CONF_PATH = config_path + 'sl_ue' + str(self.ue_id) +'.conf'
        
        self.CHANNEL_CONF_PATH = config_path + 'channelmod_rfsim_sl.conf'
        
    def _launch_command_in_terminal(self, title: str, full_command: str) -> None:
        """Launches a command in a new terminal window using a temp script."""

        # Launch in xterm-terminal
        cmd = [
            'xterm',
            '-title', title,
            '-hold',  # Keep window open
            '-e', 'bash', '-c', full_command + '; echo "Press Enter to close..."; read'
        ]

        try:
            # Launch detached process
            subprocess.Popen(cmd, start_new_session=True)
            print(f"-> Launching '{title}' in new window...")
        except Exception as e:
            print(f"Error launching terminal: {e}")

    def update_config_file(self, conf_path: str, new_snr_value: int) -> None:
        """Reads, modifies, and writes the snr_db parameter in a configuration file."""
        
        print(f"  ... Modifying '{conf_path}' with SNR = {new_snr_value} dB ...")
        
        try:
            # 1. READ the configuration file
            with open(conf_path, 'r') as file:
                lines = file.readlines()
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found at {conf_path}")

        # 2. MODIFY the content
        modified_lines = []
        found_snr = False
        target_line_prefix = 'noise_power_dB'

        # signal power is fixed at -43 dB
        noise_power_dB = -43 - new_snr_value
        
        for line in lines:
            if line.strip().startswith(target_line_prefix):
                # Found the target line! Replace the value.
                new_line = f"{target_line_prefix} = {noise_power_dB}\n"
                modified_lines.append(new_line)
                found_snr = True
            else:
                # Keep other lines as they are
                modified_lines.append(line)
        
        if not found_snr:
            print(f"Warning: '{target_line_prefix}' not found in {conf_path}. Configuration file remains unchanged.")
            return
            
        # 3. WRITE the modified content back
        with open(conf_path, 'w') as file:
            file.writelines(modified_lines)
            
        print(f"  ... Successfully updated {conf_path}.")

    def _check_oai_interface_exists(self) -> bool:
        """Check if any oai_tunue interface exists by reading /sys/class/net/"""
        import os
        
        try:
            interfaces = os.listdir('/sys/class/net/')
            return any('oaitun_ue' in iface for iface in interfaces)
        except:
            return False


    def run_simulations(self, snr: int):
        print("--- Starting NR Simulator Run ---")
        
        # 1. Base Command components for both Server and Client
        base_cmd_parts = [
            'sudo', self.APP_PATH, '--sa', '--sl-mode 2', '--rfsim', 
            '--rfsimulator.options chanmod', 
            f'--rfsimulator.serverportsl {self.SERVER_PORT}',
            '--log_config.global_log_options level,nocolor,time'
        ]

        self.update_config_file(self.CHANNEL_CONF_PATH, snr)

        if self.role == 'server':
            _cmd = (
                ' '.join(base_cmd_parts + [
                    '--sync-ref',
                    f'--rfsimulator.serveraddrsl server',
                    f'-O {self.MAIN_CONF_PATH}'
                ])
            )
            title = "NR-SERVER (Sync Ref)"
        else:
            _cmd = (
                ' '.join(base_cmd_parts + [
                    f'--rfsimulator.serveraddrsl {self.SERVER_IP}', # RF simulator connects to this IP
                    f'-O {self.MAIN_CONF_PATH}'
                ])
            )
            title = "NR-CLIENT " + str(self.ue_id)
        
        # 2. Launch both
        self._launch_command_in_terminal(title, _cmd)
        
        print("--- Monitor the nr-uesoftmodem terminals for output and password prompts. ---")

        while True:
            if self._check_oai_interface_exists():
                break    
            time.sleep(1)  # Check every second
        
    def stop(self) -> None:
        """Stops all running nr-uesoftmodem processes"""
        try:
            subprocess.run("pkill -9 -f 'bash -c.*nr-uesoftmodem'", shell=True, check=False)
            print("  ... Closed xterm windows")
        except Exception as e:
            print(f"  ... Error closing xterm: {e}")

if __name__ == '__main__':
    SIM_PARAMS = {
        'role': 'server',
        'ue_id': 1,
        'repo_path': '../FL-SemNet/',
        'server_ip': '127.0.0.1',
        'server_port': 4048
    }

    SNR_TO_TEST = 10 # in dB

    runner = NRSideLinkRunner(**SIM_PARAMS)
    runner.run_simulations(snr=SNR_TO_TEST)
    input("Press Enter to stop the simulations...\n")
    runner.stop()