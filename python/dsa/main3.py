# for loops
# for i in range(0, 10, 2):
#     print(i)

# for x in reversed(range(10, 0, -1)):
#     print(x)
# print("done")

# for f in range(1, 11):
#     if f == 5 : 
#         continue
#     else:
#         print(f)
        
# countdownclear
# timer

import time 
my_time = int(input("Enter the countdown  time in the seconds: "))
second_timer = int(input("Enter the countdown  time in the seconds for the second timer: "))

# for i in reversed(range(my_time, 0, -1)):
#     print(i)
#     time.sleep(1)
# print("Time's up!")

# for i in reversed(range(second_timer, 0, -1)):
#     print(i)
#     time.sleep(1)
# print("Time's up!")

for x in range(my_time ,0, -1):
    seconds_timer = x %  60
    minutes = int(x/60) % 60
    hours = int(x/3600) % 24
    print(f"{hours:02}:{minutes:02}:{seconds_timer:02}")
    
    time.sleep(1)
    print("Time's up!")