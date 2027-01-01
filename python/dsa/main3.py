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

# print(cars["brand"]) # Access the value for the "brand" key

# car = { # Create a dictionary of key-value pairs
# "brand": "Ford",
# "model": "Mustang",
# "year": 1964
#  }

# x = car.keys() # A live view of the dictionary's keys

# print(x) #before the change

# car["color"] = "white" # Add a key; the keys view updates automatically

# print(x) #after the change
    
# y = car.items() # A live view of the dictionary's key-value pairs
# print(y) # Show the items before changing the year
# car["year"] = 2020 # Change the existing year value
# print(y) # The items view reflects the new value

# car.update({"year" : "out of production"}) # Update the year using update()
# print(y) # The same live view reflects this change

# shopping cart program 


# items = [ ]
# prices = [ ]
# total = 0

# while True:
#     item = input("enter the food item (or 'q' to quit the task) :")
#     if item.lower() == "q":
#         break
#     else:
#         price = float(input(f"enter the price of {item}:  $ "))
#         items.append(item)
#         prices.append(price)
#         total += price
# print("----- your shoppping cart -----")
# for item, price in zip(items, prices):
#     print(item , end = f" : ${price:.2f}\n")
    
# print(f"total price : ${total:.2f}")        


# 2D LISTS
# 2D lists are lists of lists, 
# where each inner list represents a row or a column of data. 
# They are useful for representing matrices, grids, or tables of information.


# numbers = [
#     [1, 2, 3],
#     [4, 5, 6],
#     [7, 8, 9]
# ]

# for collection in numbers:
#     for number in collection:
#         print(number, end = " ")
#     print()


# groceries = [
#     ["apple", "banana", "cherry"],  
#     ["milk", "bread", "eggs"],
#     ["rice", "beans", "pasta"]
# ]

# more on dictionaries

import random
# states = {
#     "uttar pradesh" : "lucknow",
#     "maharashtra" : "mumbai",
#     "karnataka" : "bangalore",
#     "tamil nadu" : "chennai",
#     "west bengal" : "kolkata",
#     "rajasthan" : "jaipur",
#     "gujarat" : "ahmedabad",
#     "bihar" : "patna",
# } 

# skeys = random.sample(list(states.keys()), len(states))
# print(skeys)

# rkeys = random.sample(list(states),1)
# print(rkeys)

# n = random.randint(1,6)
# print(n)

# options = random.choice(["rock", "paper", "scissors"])
# print(options)

# create a random card generator that generates a random card from a standard deck of 52 cards.
# Each card should have a suit (hearts, diamonds, clubs, spades) and a rank (2-10, J, Q, K, A).

# suits = ["hearts", "diamonds", "clubs", "spades"]
# ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
# color = ["red", "black"]
# cards = [suits, ranks, color]

# random_suit = random.choice(suits)
# random_rank = random.choice(ranks)

# if random_suit in ["hearts", "diamonds"]:
#     random_color = cards[2][0]  # red
# else:
#     random_color = cards[2][1]  # black

# print(f"Random card: {random_rank} of {random_suit} ({random_color})")



# print(dir(states))
# print(states.keys())
# print()
# print(states.values())
# print()
# print(states.items())

# print(states.get("maharashtra"))

# x = states.get(input("Enter the state name to get its capital: ").lower())
# if x is not None:
#     print(x)
# else :
#     print("state not found")

# states.update({"delhi" : "new delhi"})
# states.pop("bihar")
# print(states)
# states.popitem()
# print(states)
# states.clear()
# print(states)
# import random
# random.seed(10)
# print(random.random())

# x = random.randint(1, 100)
# print(x)

# y = random.choice(list(states.keys()))


# print(states)