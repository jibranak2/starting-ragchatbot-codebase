import sys
import os

# Add backend/ to sys.path so `from search_tools import ...` etc. work without installation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
