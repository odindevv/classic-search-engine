from documents import corpus
from model import Model

def main():
    model = Model(corpus)
    top_k = 4

    print("Query system using indexing with TF-IDF!\n")
    print("Query: ", end="")

    query = str(input())
    results = model.query_search(query, top_k)

    if len(results) == 0:
        print(f"No results were found for your search ({query}).")
        return
    
    print(f"Top-{len(results)} results:")
    for i, result in enumerate(results):
        print(f"{i+1}. {result["text"]}")

if __name__ == '__main__':
    main()

