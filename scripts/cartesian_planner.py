import sys
import copy
import rospy
import moveit_commander
import moveit_msgs.msg
import geometry_msgs.msg


moveit_commander.roscpp_initialize(sys.argv)
rospy.init_node('move_group_python_interface_tutorial',
                anonymous=True)
robot = moveit_commander.RobotCommander()
scene = moveit_commander.PlanningSceneInterface()
group = moveit_commander.MoveGroupCommander("left_arm")
display_trajectory_publisher = rospy.Publisher(
                                    '/move_group/display_planned_path',
                                    moveit_msgs.msg.DisplayTrajectory)


waypoints = []
waypoints.append(group.get_current_pose().pose)

# A

wpose.position.x = 0.330587106437
wpose.position.y = 0.680298839472
wpose.position.z =0.509417521914

wpose.orientation.x = 0.886741133686
wpose.orientation.y = -0.461213970606
wpose.orientation.z = -0.0311102894965
wpose.orientation.w = -0.00199625526176

waypoints.append(copy.deepcopy(wpose))

# B

wpose.position.x = 0.319027463078
wpose.position.y = 0.696932535372
wpose.position.z = 0.38963384769

wpose.orientation.x = 0.89646727127
wpose.orientation.y = -0.441927661622
wpose.orientation.z = -0.0323472356087
wpose.orientation.w = 0.000172577279596

waypoints.append(copy.deepcopy(wpose))

# C

wpose.position.x = 0.31619260306
wpose.position.y = 0.699055646219
wpose.position.z = 0.327976309251

wpose.orientation.x = 0.896453836515
wpose.orientation.y = -0.441993767826
wpose.orientation.z = -0.0317790858886
wpose.orientation.w = 0.00145530078057

waypoints.append(copy.deepcopy(wpose))


(planABC,fraction)=group.compute_cartesian_path(waypoints,0.01,0.0)

group.go(planABC)

print "END"
