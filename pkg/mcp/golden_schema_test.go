package mcp

import "testing"

// grove_train decodes groups into []int, so its advertised item type is
// "integer", not "number". A client that trusts a "number" schema may send
// 1.5 or 1e3, which the server then rejects.
func TestTrainGroupsSchemaIsInteger(t *testing.T) {
	for _, tool := range tools {
		if tool["name"] != "grove_train" {
			continue
		}
		props := tool["inputSchema"].(map[string]any)["properties"].(map[string]any)
		items := props["groups"].(map[string]any)["items"].(map[string]any)
		if items["type"] != "integer" {
			t.Fatalf("grove_train groups items type = %v, want \"integer\" (the server decodes []int)", items["type"])
		}
		return
	}
	t.Fatal("no grove_train tool")
}
