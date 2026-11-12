"""يضيف جذر المشروع إلى المسار حتى نقدر نستورد src أثناء الاختبارات."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
