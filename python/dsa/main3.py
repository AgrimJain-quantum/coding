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

# import time 
# my_time = int(input("Enter the countdown  time in the seconds: "))
# second_timer = int(input("Enter the countdown  time in the seconds for the second timer: "))

# for i in reversed(range(my_time, 0, -1)):
#     print(i)
#     time.sleep(1)
# print("Time's up!")

# for i in reversed(range(second_timer, 0, -1)):
#     print(i)
#     time.sleep(1)
# print("Time's up!")

# for x in range(my_time ,0, -1):
#     seconds = x %  60
#     minutes = int(x/60) % 60
#     hours = int(x/3600) % 24
#     print(f"{hours:02}:{minutes:02}:{seconds:02}")
#     time.sleep(1)    
# print("Time's up!")

# nested loops : think of it as a loo inside a loop

# for x in range(3):
#     for i in range (1, 10 , 2):
#         print(i , end = " ")
        
# lets create a rectangle using nested loops

# rows = int(input("Enter the number of rows: "))
# columns = int(input("enter the number of columns:"))
# symbol = input("enter the symbol to use:")

# for x in range(rows):
#     for y in range(columns):
#         print(symbol, end = "")
#     print()
    
# types of collections in python
# 1 list = mutalable , 

fruits = ["apple", "banana", "cherry", "kiwi", "mango", "orange", "strawberry"]
# for fruit in fruits:
#     print(fruit)
# print(dir(fruits))
# print(help(fruits))
# print("kiwi2" in fruits)




fruits.append("kiwi2")
fruits.insert(8, "pineapple")
fruits.remove("banana")
fruits.pop(0)
print(len(fruits))



print(fruits)


# 2 tuple = immutable,
# 3 set = unordered collection of unique elements, 
# 4 dictionary = key value pairs
    
    