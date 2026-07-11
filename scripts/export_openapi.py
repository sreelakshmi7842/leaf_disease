import json
import sys
import os

# Put root directory in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.main import app

def export_openapi():
    # Force loading schemas and initializing OpenAPI
    openapi_schema = app.openapi()
    
    output_path = os.path.join(os.path.dirname(__file__), "..", "openapi.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(openapi_schema, f, indent=2)
        
    print(f"Successfully exported OpenAPI schema to: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    export_openapi()
