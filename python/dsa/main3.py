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

# fruits = ["apple", "banana", "cherry", "kiwi", "mango", "orange", "strawberry"]
# for fruit in fruits:
#     print(fruit)
# print(dir(fruits))
# print(help(fruits))
# print("kiwi2" in fruits)

# print(fruits[1:5])
# print(fruits[-1:-2])
# fruits.insert(2, "avacado")
# print(len(fruits))
# print(fruits)

# 2 tuple = immutable,

# questions = ("q1", "q2", "q3", "q4", "q5")
# print(len(questions))
# questions.count("q1")
# questions.index("q3")
# print(questions)


# 3 set = unordered collection of unique elements, BUT ADD/ REMOVE OK, NO DUPLICATES
# wasd = {"a", "b", "c", "d", "e", "f", "g"}
# print(len(wasd))
# # clear = wasd.clear()
# # print(clear)
# wasd.add("x")
# print(wasd)
# wasd.remove("a")
# wasd.pop()

# print(wasd)

# 4 dictionary = key value pairs
# cars = {
#     "brand" : "ford",
#     "model" : "ecosport",
#     "engine style " : "v4 enline"    
# }

# print(cars["brand"])

car = {
"brand": "Ford",
"model": "Mustang",
"year": 1964
 }

x = car.keys()

print(x) #before the change

car["color"] = "white"

print(x) #after the change
    
y = car.items()
print(y)
car["year"] = 2020
print(y)

