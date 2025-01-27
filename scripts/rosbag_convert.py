from bagpy import bagreader
from pdb import set_trace as st


b = bagreader("./test01.bag")

bmsg = b.message_by_topic("/camera/depth/color/points")

print(type(bmsg))
st()
