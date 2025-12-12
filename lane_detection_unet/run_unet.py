"""
Complete BDD100K Lane Mask Generator & Debugger
Ready to run - just update the paths at the bottom
"""

import json
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple
import os

class BDD100KLaneMaskGenerator:
    """Complete solution for generating lane masks from BDD100K annotations."""
    
    def __init__(self, img_width: int = 1280, img_height: int = 720, 
                 line_thickness: int = 25, debug: bool = True):
        self.img_width = img_width
        self.img_height = img_height
        self.line_thickness = line_thickness
        self.debug = debug
        
        self.lane_type_mapping = {
            'lane/single white': 1,
            'lane/single yellow': 2,
            'lane/double white': 3,
            'lane/double yellow': 4,
            'lane/dashed': 5,
            'lane/road curb': 6,
            'crosswalk': 7,
        }
    
    def load_json(self, json_path: str):
        """Load JSON file."""
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def diagnose_json(self, json_path: str):
        """Full diagnostic of JSON structure."""
        print(f"\n{'='*80}")
        print(f"DIAGNOSING: {Path(json_path).name}")
        print(f"{'='*80}\n")
        
        data = self.load_json(json_path)
        
        # Determine structure
        print(f"1. JSON Type: {type(data).__name__}")
        
        if isinstance(data, list):
            print(f"   - List with {len(data)} items")
            sample = data[0] if data else {}
        else:
            print(f"   - Single dictionary object")
            sample = data
        
        print(f"\n2. Top-level keys: {list(sample.keys())}")
        
        # Look for labels
        label_keys = ['labels', 'frames', 'annotations', 'objects']
        found_key = None
        
        for key in label_keys:
            if key in sample:
                found_key = key
                break
        
        if found_key:
            print(f"\n3. Found annotations under key: '{found_key}'")
            labels = sample[found_key]
            
            if isinstance(labels, dict):
                labels = [labels]
            
            print(f"   - Number of labels: {len(labels)}")
            
            # Analyze first few labels
            lane_count = 0
            poly_count = 0
            
            for i, label in enumerate(labels[:5]):
                print(f"\n   Label {i}:")
                if 'category' in label:
                    print(f"   - Category: {label['category']}")
                    if 'lane' in label['category'].lower():
                        lane_count += 1
                
                # Check for polyline data
                poly_keys = ['poly2d', 'polyline', 'polygon', 'segmentation']
                found_poly = None
                
                for pk in poly_keys:
                    if pk in label:
                        found_poly = pk
                        break
                
                if found_poly:
                    poly_count += 1
                    poly_data = label[found_poly]
                    
                    if isinstance(poly_data, dict):
                        poly_data = [poly_data]
                    
                    print(f"   - Found {len(poly_data)} polylines under '{found_poly}'")
                    
                    if poly_data and 'vertices' in poly_data[0]:
                        vertices = poly_data[0]['vertices']
                        print(f"   - Vertices count: {len(vertices)}")
                        
                        if vertices:
                            print(f"   - Sample vertex: {vertices[0]}")
                            
                            # Extract coordinates
                            x_vals = []
                            y_vals = []
                            
                            for v in vertices[:10]:
                                if isinstance(v, dict):
                                    x = v.get('x', v.get('X'))
                                    y = v.get('y', v.get('Y'))
                                    if x is not None:
                                        x_vals.append(x)
                                        y_vals.append(y)
                            
                            if x_vals:
                                print(f"   - X range: [{min(x_vals):.2f}, {max(x_vals):.2f}]")
                                print(f"   - Y range: [{min(y_vals):.2f}, {max(y_vals):.2f}]")
                                
                                # Check if normalized
                                if max(x_vals) <= 1.0:
                                    print(f"   ⚠ WARNING: Coordinates appear NORMALIZED (0-1)")
                                    print(f"   → Need to scale by image dimensions!")
            
            print(f"\n4. Summary:")
            print(f"   - Lane annotations: {lane_count}")
            print(f"   - Labels with polylines: {poly_count}")
        else:
            print(f"\n3. ⚠ WARNING: No label data found!")
            print(f"   Tried keys: {label_keys}")
        
        return data
    
    def extract_polylines(self, data: Dict) -> List[Tuple[np.ndarray, int, bool]]:
        """Extract polylines from JSON data."""
        polylines = []
        
        # Handle list or single dict
        frames = data if isinstance(data, list) else [data]
        
        for frame in frames:
            # Find labels - BDD100K format has 'labels' directly in each frame
            labels = frame.get('labels', [])
            
            if not labels:
                continue
            
            if isinstance(labels, dict):
                labels = [labels]
            
            for label in labels:
                # Skip non-lane categories
                category = label.get('category', '')
                if 'lane' not in category.lower():
                    continue
                
                # Find poly2d data - BDD100K stores it directly
                poly_data = label.get('poly2d', [])
                
                if not poly_data:
                    continue
                
                if isinstance(poly_data, dict):
                    poly_data = [poly_data]
                
                for poly in poly_data:
                    # Extract vertices - BDD100K format: [[x,y], [x,y], ...]
                    vertices = poly.get('vertices', [])
                    
                    if not vertices or len(vertices) < 2:
                        continue
                    
                    # Parse vertices - BDD100K format is list of [x, y] pairs
                    points = []
                    for v in vertices:
                        if isinstance(v, (list, tuple)) and len(v) >= 2:
                            x, y = float(v[0]), float(v[1])
                            points.append([x, y])
                        elif isinstance(v, dict):
                            x = v.get('x', v.get('X'))
                            y = v.get('y', v.get('Y'))
                            if x is not None and y is not None:
                                points.append([float(x), float(y)])
                    
                    if len(points) < 2:
                        continue
                    
                    vertices_array = np.array(points, dtype=np.float32)
                    
                    
                    # Check if coordinates are normalized (BDD100K uses pixel coordinates)
                    if vertices_array.max() <= 1.0:
                        if self.debug:
                            print(f"   → Scaling normalized coordinates")
                        vertices_array[:, 0] *= self.img_width
                        vertices_array[:, 1] *= self.img_height
                    
                    # Get lane attributes
                    attributes = label.get('attributes', {})
                    lane_type = attributes.get('laneType', 'unknown')
                    
                    # Map to class ID
                    class_id = 1  # Default
                    if 'white' in lane_type.lower():
                        class_id = 1
                    elif 'yellow' in lane_type.lower():
                        class_id = 2
                    elif 'curb' in lane_type.lower():
                        class_id = 6
                    
                    closed = poly.get('closed', False)
                    
                    polylines.append((vertices_array, class_id, closed))
                    
                    if self.debug:
                        print(f"   ✓ Lane: {lane_type}, {len(points)} vertices, "
                              f"x=[{vertices_array[:, 0].min():.0f}-{vertices_array[:, 0].max():.0f}], "
                              f"y=[{vertices_array[:, 1].min():.0f}-{vertices_array[:, 1].max():.0f}]")
        
        return polylines
    
    def interpolate_polyline(self, vertices: np.ndarray, num_points: int = 300) -> np.ndarray:
        """Interpolate polyline for smooth curves."""
        if len(vertices) < 2:
            return vertices
        
        distances = np.sqrt(np.sum(np.diff(vertices, axis=0)**2, axis=1))
        cumulative = np.concatenate([[0], np.cumsum(distances)])
        
        total = cumulative[-1]
        if total == 0:
            return vertices
        
        even_dist = np.linspace(0, total, num_points)
        
        x_interp = np.interp(even_dist, cumulative, vertices[:, 0])
        y_interp = np.interp(even_dist, cumulative, vertices[:, 1])
        
        return np.column_stack([x_interp, y_interp])
    
    def create_mask(self, polylines: List[Tuple[np.ndarray, int, bool]], 
                   binary: bool = True) -> np.ndarray:
        """Create lane mask from polylines."""
        mask = np.zeros((self.img_height, self.img_width), dtype=np.uint8)
        
        if not polylines:
            if self.debug:
                print(f"   ⚠ No polylines to draw")
            return mask
        
        if self.debug:
            print(f"\n   Creating mask from {len(polylines)} polylines...")
        
        for idx, (vertices, class_id, closed) in enumerate(polylines):
            # Interpolate
            dense = self.interpolate_polyline(vertices, num_points=300)
            
            # Convert to int
            points = dense.astype(np.int32)
            
            # Clip to bounds
            points[:, 0] = np.clip(points[:, 0], 0, self.img_width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, self.img_height - 1)
            
            # Draw value
            value = 255 if binary else class_id
            
            # Draw polyline
            cv2.polylines(mask, [points], closed, value, 
                         self.line_thickness, lineType=cv2.LINE_AA)
            
            # Fill if closed
            if closed:
                cv2.fillPoly(mask, [points], value)
            
            if self.debug:
                print(f"   ✓ Drew polyline {idx + 1}/{len(polylines)}")
        
        # Statistics
        non_zero = np.count_nonzero(mask)
        percentage = (non_zero / mask.size) * 100
        
        if self.debug:
            print(f"\n   Mask Statistics:")
            print(f"   - Size: {mask.shape}")
            print(f"   - Non-zero pixels: {non_zero:,} ({percentage:.2f}%)")
            print(f"   - Min: {mask.min()}, Max: {mask.max()}")
            print(f"   - Mean: {mask.mean():.2f}")
        
        if non_zero == 0:
            print(f"   ❌ WARNING: Mask is completely BLACK!")
        elif percentage < 0.5:
            print(f"   ⚠ WARNING: Mask has very few pixels ({percentage:.2f}%)")
            print(f"   → Try increasing line_thickness to {self.line_thickness + 10}")
        else:
            print(f"   ✓ Mask looks GOOD!")
        
        return mask
    
    def create_visualization(self, mask: np.ndarray) -> np.ndarray:
        """Create colored visualization."""
        if mask.max() == 0:
            return np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        
        # Apply colormap
        normalized = (mask.astype(np.float32) / mask.max() * 255).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        
        # Make background black
        colored[mask == 0] = [0, 0, 0]
        
        return colored
    
    def test_single_file(self, json_path: str, image_path: str = None, 
                        output_dir: str = './test_output'):
        """Test mask generation on a single file."""
        print(f"\n{'#'*80}")
        print(f"# TESTING MASK GENERATION")
        print(f"{'#'*80}")
        
        # Step 1: Diagnose
        data = self.diagnose_json(json_path)
        
        # Step 2: Extract polylines
        print(f"\n{'='*80}")
        print(f"EXTRACTING POLYLINES")
        print(f"{'='*80}\n")
        
        polylines = self.extract_polylines(data)
        
        if not polylines:
            print(f"\n❌ No polylines found in this file!")
            print(f"Possible reasons:")
            print(f"  1. This frame has no lane annotations (common in BDD100K)")
            print(f"  2. JSON structure is different than expected")
            print(f"  3. Wrong file or corrupted data")
            return
        
        print(f"\n✓ Extracted {len(polylines)} polylines")
        
        # Step 3: Create mask
        print(f"\n{'='*80}")
        print(f"CREATING MASK")
        print(f"{'='*80}")
        
        mask = self.create_mask(polylines, binary=True)
        
        # Step 4: Save outputs
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save mask
        mask_file = output_path / 'test_mask.png'
        cv2.imwrite(str(mask_file), mask)
        print(f"\n   ✓ Saved mask: {mask_file}")
        
        # Save visualization
        vis = self.create_visualization(mask)
        vis_file = output_path / 'test_visualization.png'
        cv2.imwrite(str(vis_file), vis)
        print(f"   ✓ Saved visualization: {vis_file}")
        
        # Save overlay if image provided
        if image_path and Path(image_path).exists():
            img = cv2.imread(image_path)
            if img is not None:
                # Resize if needed
                if img.shape[:2] != (self.img_height, self.img_width):
                    img = cv2.resize(img, (self.img_width, self.img_height))
                
                # Create overlay
                overlay = img.copy()
                mask_colored = np.zeros_like(img)
                mask_colored[mask > 0] = [0, 255, 0]  # Green
                
                overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
                
                overlay_file = output_path / 'test_overlay.png'
                cv2.imwrite(str(overlay_file), overlay)
                print(f"   ✓ Saved overlay: {overlay_file}")
        
        print(f"\n{'#'*80}")
        print(f"# TEST COMPLETE!")
        print(f"# Check folder: {output_dir}")
        print(f"# - test_mask.png (should show WHITE lines on black)")
        print(f"# - test_visualization.png (colored heatmap)")
        print(f"# - test_overlay.png (if image provided)")
        print(f"{'#'*80}\n")
    
    def batch_process(self, json_dir: str, output_dir: str, 
                     image_dir: str = None, binary: bool = True):
        """Process all JSON files in a directory."""
        print(f"\n{'='*80}")
        print(f"BATCH PROCESSING")
        print(f"{'='*80}\n")
        
        self.debug = False  # Turn off verbose output
        
        json_files = list(Path(json_dir).glob('*.json'))
        print(f"Found {len(json_files)} JSON files\n")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        success_count = 0
        empty_count = 0
        
        for json_file in json_files:
            print(f"Processing: {json_file.name}...", end=' ')
            
            try:
                data = self.load_json(json_file)
                polylines = self.extract_polylines(data)
                
                if not polylines:
                    print(f"[NO LANES]")
                    empty_count += 1
                    continue
                
                mask = self.create_mask(polylines, binary=binary)
                
                # Save mask
                mask_file = output_path / f"{json_file.stem}.png"
                cv2.imwrite(str(mask_file), mask)
                
                success_count += 1
                print(f"[OK - {len(polylines)} lanes]")
                
            except Exception as e:
                print(f"[ERROR: {e}]")
        
        print(f"\n{'='*80}")
        print(f"BATCH COMPLETE")
        print(f"  - Successfully processed: {success_count}")
        print(f"  - Empty (no lanes): {empty_count}")
        print(f"  - Total: {len(json_files)}")
        print(f"  - Output: {output_dir}")
        print(f"{'='*80}\n")


# ============================================================================
# MAIN EXECUTION - UPDATE PATHS HERE
# ============================================================================

if __name__ == "__main__":
    # Initialize generator
    generator = BDD100KLaneMaskGenerator(
        img_width=1280,
        img_height=720,
        line_thickness=25,  # Increase if masks are still too thin
        debug=True
    )
    
    # ========================================================================
    # TEST 1: Single file test (RECOMMENDED - Start here!)
    # ========================================================================
    print("="*80)
    print("TEST 1: Single File Test")
    print("="*80)
    
    # UPDATE THESE PATHS:
    json_file = r"C:\Users\kinim\Desktop\autnomous\dataset\train\annotations\bdd100k_labels_images_train.json"
    image_file =r"C:\Users\kinim\Desktop\autnomous\dataset\train\images"# Optional
    
    # Run test
    generator.test_single_file(
        json_path=json_file,
        image_path=image_file,  # Set to None if no image
        output_dir=r"C:\Users\kinim\Desktop\autnomous\output"
    )
    
    # ========================================================================
    # TEST 2: Batch process all files (Run after Test 1 succeeds)
    # ========================================================================
    # Uncomment below after single file test works:
    
    
    print("\n" + "="*80)
    print("TEST 2: Batch Processing")
    print("="*80)
    
    generator.batch_process(
        json_dir=r,
        output_dir=r,
        binary=True  # True for binary masks, False for multi-class
    )
    
    
    print("\n✓ Script finished! Check the output folder for results.")