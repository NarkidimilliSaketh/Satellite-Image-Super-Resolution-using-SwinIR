import psutil
import time

class HardwareMonitor:
    def __init__(self):
        self.start_cpu = 0
        self.start_ram = 0
        self.end_cpu = 0
        self.end_ram = 0

    def start(self):
        # psutil.cpu_percent with interval=None is non-blocking but needs to be called twice
        psutil.cpu_percent(interval=None)
        self.start_ram = psutil.virtual_memory().used
        
    def stop(self):
        self.end_cpu = psutil.cpu_percent(interval=None)
        self.end_ram = psutil.virtual_memory().used

    def get_metrics(self):
        # Return CPU percentage and RAM usage difference in MB
        ram_diff_mb = max(0, (self.end_ram - self.start_ram) / (1024 * 1024))
        return {
            "cpu_usage_percent": self.end_cpu,
            "ram_used_mb": ram_diff_mb
        }
