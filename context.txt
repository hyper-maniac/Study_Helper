# 2 Pointer

## 1. Introduction to Two Pointers Technique
The Two Pointers technique is a popular strategy used in array and string problems. It involves using two pointers, which can move in the same or different directions, to traverse the data structure.

### Types of Two Pointers Techniques
There are several types of Two Pointers techniques:

* **Opposite Direction**: Two pointers start at opposite ends of the array or string and move towards each other.
* **Same Direction**: Two pointers start at the same end of the array or string and move in the same direction.
* **Sliding Window**: Two pointers are used to create a sliding window that moves over the array or string.

### Example Problem: Pair Sum
Given a sorted array `arr` and a target sum `target`, find a pair of elements in the array that add up to the target sum.

### Pseudocode
```markdown
Function pairSum(arr, target):
 left =0
 right = length(arr) -1

While left < right:
 currentSum = arr[left] + arr[right]
 If currentSum == target:
 Return (arr[left], arr[right])
 ElseIf currentSum < target:
 left = left +1
 Else:
 right = right -1

Return None
```

### Code Example (Python)
```python
def pair_sum(arr, target):
 left =0
 right = len(arr) -1

 while left < right:
  current_sum = arr[left] + arr[right]
  if current_sum == target:
   return (arr[left], arr[right])
  elif current_sum < target:
   left += 1
  else:
   right -= 1

 return None
```

## 2. When to Use Two Pointers

### Understanding the Basics

Before diving into the technique, let's define some basic terms:

* **Pointer**: A variable that stores the memory address of another variable.

### When to Use Two Pointers

* **Pairs of elements**: When you need to compare or process pairs of elements in an array or string.
* **Window-based problems**: When you need to maintain a window of elements and move it through the data structure.

### Example: Finding Pairs of Elements

#### Pseudocode
```markdown
Input: arr = [1,2,3,4,5], target_sum =7
Output: [(2,5), (3,4)]

function find_pairs(arr, target_sum):
 arr.sort() 
 left =0 
 right = len(arr) -1 

while left < right:
 current_sum = arr[left] + arr[right]
 if current_sum == target_sum:
 print((arr[left], arr[right]))
 left +=1
 right -=1
 elif current_sum < target_sum:
 left +=1
 else:
 right -=1
```

## 2.1. Sorted Input
In many algorithms, the input data is expected to be sorted in a specific order, typically ascending or descending. 

### Example: Binary Search
The binary search algorithm is a classic example of an algorithm that relies on sorted input. 

#### Pseudocode
```markdown
function binarySearch(arr, target):
 low =0
 high = arr.length -1

while low <= high:
 mid = (low + high) /2
 if arr[mid] == target:
 return mid
 else if arr[mid] < target:
 low = mid +1
 else:
 high = mid -1

return -1 
```

#### Code Example (Python)
```python
def binary_search(arr, target):
 low =0
 high = len(arr) -1

 while low <= high:
  mid = (low + high) //2
  if arr[mid] == target:
   return mid
  elif arr[mid] < target:
   low = mid +1
  else:
   high = mid -1

 return -1 
```

## 2.2 Pairs or Subarrays
In various algorithmic problems, we often encounter the requirement to process pairs or subarrays within a given array. 

### Understanding Pairs and Subarrays
- **Pairs**: A pair consists of two elements. 
- **Subarrays**: A subarray is a contiguous subset of an array. 

### Processing Pairs
When dealing with pairs, especially consecutive pairs, we can iterate through the array and consider each element and the next one as a pair.

#### Example: Finding Consecutive Pairs with a Given Sum
Suppose we have an array `[1,2,3,4,5]` and we want to find all consecutive pairs whose sum is `7`.

## 2.3. Sliding Window Problems
The Sliding Window technique is a popular approach used to solve problems that require examining a subset of data from a larger set of data. 

### Problem Characteristics
Sliding Window problems typically have the following characteristics:

* The problem requires examining a subset of data from a larger set.
* The subset of data is usually contiguous.
* The size of the subset is fixed or has a specific constraint.

### Basic Sliding Window Template
The basic template for a Sliding Window problem can be represented in pseudocode as follows:

```pseudocode
def sliding_window(arr, window_size):
 if len(arr) < window_size:
 return 

left =0
 right = window_size -1
 window_sum = sum(arr[left:right+1])

return 
```

## 2.4. Linked Lists (Slow-Fast pointers)
### Introduction to Linked Lists and Slow-Fast Pointers

A linked list is a linear data structure where each element is a separate object, and each element (or "node") points to the next node in the sequence. 

### Slow-Fast Pointers Technique

The slow-fast pointers technique, also known as the "tortoise and the hare" algorithm, is commonly used in linked lists. 

### Detecting Cycles with Slow-Fast Pointers

To detect a cycle, we initialize two pointers, `slow` and `fast`, to the head of the list. 

```markdown
function hasCycle(head):
 if head is null or head.next is null:
 return false

slow = head
 fast = head.next

while slow != fast:
 if fast is null or fast.next is null:
 return false
 slow = slow.next 
 fast = fast.next.next 

return true
```

## 2.5 Optimization Over Brute Force
When dealing with computational problems, especially those that involve making a choice from a large set of possibilities, two common strategies come to mind: brute force and optimization. 

### Brute Force Example
To illustrate the difference, consider a simple example where we want to find the maximum value in an array of integers. 

```python
def find_max_brute_force(arr):
 max_val = arr[0]
 for i in range(len(arr)):
  if arr[i] > max_val:
   max_val = arr[i]
 return max_val
```

### Optimization Example
An optimized approach to the same problem would still involve iterating through the array but would stop as soon as it finds an element that could potentially be the maximum 

```python
def find_max_optimized(arr):
 max_val = float('-inf') 
 for val in arr:
  if val > max_val:
   max_val = val
 return max_val
```

## 3. Basic Approach: Naive Method
The Naive Method is a straightforward approach used to solve the closest pair problem. 

### Problem Statement
Given a set of points `P = {(x1, y1), (x2, y2), ..., (xn, yn)}` in a2D plane, find the closest pair of points. 

### Distance Calculation
The Euclidean distance `d` between two points `(x1, y1)` and `(x2, y2)` in a2D plane is given by:

```plaintext
d = sqrt((x2 - x1)^2 + (y2 - y1)^2)
```

### Pseudocode
The pseudocode for the Naive Method is as follows:

```markdown
function naiveClosestPair(points):
 minDistance = infinity
 closestPair = null

for i from0 to length(points) -1:
 for j from i +1 to length(points) -1:
 distance = calculateDistance(points[i], points[j])
 if distance < minDistance:
 minDistance = distance
 closestPair = (points[i], points[j])

return closestPair, minDistance

function calculateDistance(point1, point2):
 return sqrt((point2.x - point1.x)^2 + (point2.y - point1.y)^2)
```

## References
- https://www.geeksforgeeks.org/dsa/two-pointers-technique/
- https://algodaily.com/lessons/using-the-two-pointer-technique
- https://leetcode.com/problems/longest-substring-without-repeating-characters/description/
- https://www.w3.org/WAI/WCAG21/Understanding/pointer-cancellation.html