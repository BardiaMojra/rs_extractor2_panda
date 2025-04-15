import open3d as o3d



# Load your xyzrgb point cloud data (assuming it's already in a suitable format)

points = o3d.utility.Vector3dVector(np.array(your_xyzrgb_data))



# Create a point cloud object

pcd = o3d.geometry.PointCloud()

pcd.points = points



# Set color information

pcd.colors = o3d.utility.Vector3dVector(np.array(your_rgb_color_data))



# Save as PLY file

o3d.io.write_point_cloud("output.ply", pcd)
