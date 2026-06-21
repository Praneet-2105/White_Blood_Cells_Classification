from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static

from WBC_Classification import views as main_views
from Admin import views as admin_views
from users import views as user_views

urlpatterns = [
    path('django-admin/', admin.site.urls),

    # Public pages
    path('',          main_views.index,      name='index'),
    path('index/',    main_views.index,      name='index'),

    # Admin auth
    path('AdminLogin/',     main_views.AdminLogin,        name='AdminLogin'),
    path('AdminLoginCheck/',admin_views.AdminLoginCheck,  name='AdminLoginCheck'),
    path('AdminHome/',      admin_views.AdminHome,        name='AdminHome'),
    path('AdminLogout/',    admin_views.AdminLogout,      name='AdminLogout'),

    # Admin user management
    path('userDetails/',    admin_views.RegisterUsersView, name='RegisterUsersView'),
    path('ActivUsers/',     admin_views.ActivaUsers,       name='activate_users'),
    path('DeleteUsers/',    admin_views.DeleteUsers,       name='delete_users'),

    # User auth
    path('UserLogin/',         main_views.UserLogin,          name='UserLogin'),
    path('UserLoginCheck/',    user_views.UserLoginCheck,     name='UserLoginCheck'),
    path('UserRegisterForm/',  user_views.UserRegisterActions, name='UserRegisterForm'),
    path('UserHome/',          user_views.UserHome,           name='UserHome'),
    path('UserLogout/',        user_views.UserLogout,         name='UserLogout'),

    # ML features
    path('training/',    user_views.training,    name='training'),
    path('predictions/', user_views.predictions, name='predictions'),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
