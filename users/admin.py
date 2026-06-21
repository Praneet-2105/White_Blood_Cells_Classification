from django.contrib import admin
from .models import UserRegistrationModel

@admin.register(UserRegistrationModel)
class UserRegistrationAdmin(admin.ModelAdmin):
    list_display  = ('name', 'loginid', 'email', 'mobile', 'city', 'status')
    list_filter   = ('status', 'city', 'state')
    search_fields = ('name', 'loginid', 'email')
    actions       = ['activate_users']

    def activate_users(self, request, queryset):
        queryset.update(status='activated')
        self.message_user(request, "Selected users activated.")
    activate_users.short_description = "Activate selected users"
